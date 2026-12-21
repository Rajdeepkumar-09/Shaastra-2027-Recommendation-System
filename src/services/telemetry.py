"""Non-blocking telemetry logger for POST /api/v1/events/log."""

from __future__ import annotations

import json
import threading
from collections import deque
from pathlib import Path

from src.schemas.events import TelemetryEvent


class TelemetryLogger:
    """Records telemetry events in an in-memory buffer and optional thread-safe JSONL file."""

    def __init__(self, log_path: Path | None = None, *, maxlen: int = 10_000) -> None:
        self.log_path = log_path
        self.buffer: deque[TelemetryEvent] = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    def record(self, event: TelemetryEvent) -> None:
        with self._lock:
            self.buffer.append(event)
            if self.log_path is not None:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(event.model_dump(mode="json")) + "\n")
