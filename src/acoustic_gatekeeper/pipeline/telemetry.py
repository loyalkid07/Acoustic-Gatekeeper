"""Thread-safe tool-progress telemetry channel.

Spec §4.3 (agentvault_gatekeeper_changes_spec): the pipe is defined here, in
acoustic_gatekeeper. AgentVault does NOT import this — it receives the pipe
factory as a Callable[[], Any] and creates instances by calling it. The tool
author declares ``ctx_pipe`` in their signature and receives a pipe instance.

Framework integrations consume traces and translate them into
``ToolCallProgress`` events. The core filler strategy can then render safe,
context-aware progress without coupling tool execution to TTS.

Thread safety: emit_trace() uses loop.call_soon_threadsafe() so it is safe
to call from a thread pool (asyncio.to_thread / run_in_executor). The asyncio
event loop itself is single-threaded.
"""

import asyncio
import logging
from collections.abc import Callable

logger = logging.getLogger(__name__)


class TelemetryContextPipe:
    """Per-tool-call telemetry channel from tool → Neural-Padding.

    One instance is created per tool execution (by the telemetry_pipe_factory
    registered with ToolRegistry). Concurrent tool calls each get their own
    instance — no shared state between instances.

    Parameters
    ----------
    loop:
        The running event loop. Required for thread-safe emit from thread pools.
        If None, asyncio.get_event_loop() is called at emit time (asyncio
        context assumed).
    maxsize:
        Internal queue depth. Default 50 is enough for one tool execution.
        The queue is never read in v1, so overflow is non-critical.
    """

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop | None = None,
        maxsize: int = 50,
    ) -> None:
        if loop is None:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
        self._loop = loop
        # A framework integration consumes this queue and publishes progress.
        self.queue: asyncio.Queue[str] = asyncio.Queue(maxsize=maxsize)

    def emit_trace(self, msg: str) -> None:
        """Emit a live progress trace from the executing tool.

        Thread-safe: can be called from a thread pool. The trace is put on
        an asyncio.Queue via call_soon_threadsafe so the event loop receives
        it without blocking.

        A host integration consumes this queue, attaches tool/turn/generation
        identity, and publishes ``ToolCallProgress`` to the Gatekeeper engine.

        Example (in a tool function)::

            @tool
            async def query_inventory(sku: str, ctx_pipe=None) -> str:
                if ctx_pipe:
                    ctx_pipe.emit_trace("Connecting to inventory API")
                result = await fetch_inventory(sku)
                if ctx_pipe:
                    ctx_pipe.emit_trace(f"Found {len(result)} records")
                return str(result)
        """
        loop = self._loop
        if loop is None or loop.is_closed():
            logger.warning(
                "TelemetryContextPipe has no running event loop; trace dropped: %r",
                msg[:80],
            )
            return
        try:
            # call_soon_threadsafe is safe from both the event loop thread and
            # any thread pool worker. put_nowait is called on the event loop
            # thread, so it never races with asyncio internals.
            loop.call_soon_threadsafe(self._enqueue, msg)
        except RuntimeError:
            # Event loop closed (e.g. during test teardown). Drop silently.
            pass

    def _enqueue(self, msg: str) -> None:
        """Run on the owning event loop and drop safely on overflow."""
        try:
            self.queue.put_nowait(msg)
        except asyncio.QueueFull:
            logger.debug("TelemetryContextPipe queue full, trace dropped: %r", msg[:80])

    async def next_trace(self, wait_seconds: float | None = None) -> str | None:
        """Read the next trace, optionally returning ``None`` on timeout."""
        if wait_seconds is None:
            return await self.queue.get()
        try:
            return await asyncio.wait_for(self.queue.get(), timeout=wait_seconds)
        except TimeoutError:
            return None


def make_pipe_factory(
    loop: asyncio.AbstractEventLoop | None = None,
) -> Callable[[], TelemetryContextPipe]:
    """Return a factory that creates TelemetryContextPipe instances.

    This is what you pass as ``telemetry_pipe_factory`` to ToolRegistry.

    Example::

        import asyncio
        from acoustic_gatekeeper.pipeline.telemetry import make_pipe_factory

        registry = ToolRegistry(
            tools=[my_tool],
            filler_llm=llm_callable,
            telemetry_pipe_factory=make_pipe_factory(),
        )
    """
    def _factory() -> TelemetryContextPipe:
        return TelemetryContextPipe(loop=loop)
    return _factory
