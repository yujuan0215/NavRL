"""Task 2 allocator command schema for RETURN_TO_BASE (BLOCKED on platform runner).

Defines the command representation and state transitions for an allocator to
explicitly request hovering (None), flying to a station (station_id), or
returning to its assigned base/docking point (RETURN_TO_BASE).

Status: BLOCKED — Requires benchmark/mission_runner.py modification to accept
non-station return commands.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class AllocatorCommandKind(str, Enum):
    HOVER = "hover"
    STATION = "station"
    RETURN_TO_BASE = "return_to_base"


@dataclass(frozen=True)
class AllocatorCommand:
    kind: AllocatorCommandKind
    station_id: Optional[str] = None

    def to_legacy_or_wire(self):
        """Convert to legacy wire format where possible; RETURN_TO_BASE requires platform support."""
        if self.kind == AllocatorCommandKind.HOVER:
            return None
        if self.kind == AllocatorCommandKind.STATION:
            if not self.station_id:
                raise ValueError("STATION command requires station_id")
            return self.station_id
        return {"action": "return_to_base"}


RETURN_TO_BASE_SENTINEL = "__RETURN_TO_BASE__"
