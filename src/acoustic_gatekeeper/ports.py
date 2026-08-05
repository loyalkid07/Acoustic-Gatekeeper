"""Host-side capability contracts for framework integrations."""

from __future__ import annotations

from typing import Protocol

from acoustic_gatekeeper.actions import GatekeeperOutput


class GatekeeperHost(Protocol):
    """Execute actions using a framework's native cancellation/audio APIs."""

    async def execute(self, action: GatekeeperOutput) -> None:
        ...
