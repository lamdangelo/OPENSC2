"""State snapshot port.

The transient loop rolls a rejected time step back through this port: it
captures the evolving state of the run before a step and restores it when
the step violates the time-stepping tolerance. The adapter decides which
quantities make up that state (the checkpoint set).
"""

from __future__ import annotations

from typing import Any, Protocol


class StateSnapshot(Protocol):
    def capture(self, simulation) -> Any:
        """Return an independent copy of the evolving simulation state."""
        ...

    def restore(self, simulation, state: Any) -> None:
        """Overwrite the evolving simulation state with ``state``."""
        ...
