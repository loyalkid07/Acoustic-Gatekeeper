"""Optional asyncio runtime around the framework-neutral engine."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from typing import cast

from acoustic_gatekeeper.engine import GatekeeperEngine
from acoustic_gatekeeper.events import GatekeeperInput, SessionClosed
from acoustic_gatekeeper.ports import GatekeeperHost

_STOP = object()


class AsyncGatekeeperRuntime:
    """Sequentially process events and execute emitted host actions.

    The bounded event queue provides backpressure. Events are deliberately
    processed in arrival order because interruption and tool lifecycle actions
    are ordering-sensitive. Independent sessions can use independent runtime
    instances when parallel action dispatch is required.
    """

    def __init__(
        self,
        *,
        engine: GatekeeperEngine,
        host: GatekeeperHost,
        max_queue_size: int = 128,
    ) -> None:
        if max_queue_size < 1:
            raise ValueError("max_queue_size must be >= 1")
        self._engine = engine
        self._host = host
        self._queue: asyncio.Queue[GatekeeperInput | object] = asyncio.Queue(
            maxsize=max_queue_size
        )
        self._task: asyncio.Task[None] | None = None
        self._failure: BaseException | None = None
        self._sessions: set[str] = set()

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    async def start(self) -> None:
        if self.running:
            return
        if self._task is not None and self._task.done():
            self._raise_if_failed()
        self._failure = None
        self._task = asyncio.create_task(self._run(), name="acoustic_gatekeeper_runtime")

    async def publish(self, event: GatekeeperInput) -> None:
        self._raise_if_failed()
        if not self.running:
            raise RuntimeError("runtime is not started")
        await self._queue.put(event)
        self._sessions.add(event.session_id)

    async def join(self) -> None:
        """Wait until all events accepted so far have been handled."""

        self._raise_if_failed()
        join_task = asyncio.create_task(self._queue.join())
        runtime_task = self._task
        if runtime_task is None:
            join_task.cancel()
            raise RuntimeError("runtime is not started")
        done, _ = await asyncio.wait(
            {join_task, runtime_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if runtime_task in done and self._failure is not None:
            join_task.cancel()
            with suppress(asyncio.CancelledError):
                await join_task
            self._raise_if_failed()
        await join_task
        self._raise_if_failed()

    async def stop(self) -> None:
        task = self._task
        if task is None:
            return
        if not task.done():
            # Close known sessions through the normal engine contract first.
            for session_id in tuple(self._sessions):
                await self._queue.put(SessionClosed(session_id=session_id))
            await self._queue.put(_STOP)
        try:
            await task
        except asyncio.CancelledError:
            pass
        except BaseException:
            # _run stores the original error; expose a stable runtime boundary
            # below while preserving it as the chained cause.
            pass
        self._task = None
        self._sessions.clear()
        self._raise_if_failed()

    async def _run(self) -> None:
        try:
            while True:
                item = await self._queue.get()
                try:
                    if item is _STOP:
                        return
                    event = cast(GatekeeperInput, item)
                    actions = await self._engine.handle(event)
                    if isinstance(event, SessionClosed):
                        self._sessions.discard(event.session_id)
                    for action in actions:
                        await self._host.execute(action)
                finally:
                    self._queue.task_done()
        except asyncio.CancelledError:
            raise
        except BaseException as exc:
            self._failure = exc
            raise

    def _raise_if_failed(self) -> None:
        if self._failure is not None:
            raise RuntimeError("runtime task failed") from self._failure
