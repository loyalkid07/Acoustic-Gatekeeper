"""Compatibility façade for the optional asyncio middleware runtime.

Historically ``GatekeeperPipeline`` directly owned STT, TTS, AgentVault, and
PCM queues. That made the package a partial voice platform instead of reusable
middleware. The public class now delegates to :class:`AsyncGatekeeperRuntime`:
framework adapters publish normalized events and a host executes typed actions.
"""

from __future__ import annotations

from acoustic_gatekeeper.engine import GatekeeperEngine
from acoustic_gatekeeper.events import GatekeeperInput
from acoustic_gatekeeper.ports import GatekeeperHost
from acoustic_gatekeeper.runtime import AsyncGatekeeperRuntime


class GatekeeperPipeline:
    """Backward-named façade over the framework-neutral asyncio runtime.

    New integrations may use :class:`AsyncGatekeeperRuntime` directly. This
    façade remains to give existing imports a clear migration path without
    reintroducing provider or transport ownership.
    """

    def __init__(
        self,
        *,
        host: GatekeeperHost,
        engine: GatekeeperEngine | None = None,
        max_queue_size: int = 128,
    ) -> None:
        self.engine = engine or GatekeeperEngine()
        self._runtime = AsyncGatekeeperRuntime(
            engine=self.engine,
            host=host,
            max_queue_size=max_queue_size,
        )

    @property
    def running(self) -> bool:
        return self._runtime.running

    async def start(self) -> None:
        await self._runtime.start()

    async def publish(self, event: GatekeeperInput) -> None:
        await self._runtime.publish(event)

    async def join(self) -> None:
        await self._runtime.join()

    async def stop(self) -> None:
        await self._runtime.stop()

    async def __aenter__(self) -> GatekeeperPipeline:
        await self.start()
        return self

    async def __aexit__(self, exc_type, exc, traceback) -> None:
        del exc_type, exc, traceback
        await self.stop()
