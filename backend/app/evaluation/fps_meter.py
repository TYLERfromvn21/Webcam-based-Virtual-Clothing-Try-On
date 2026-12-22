"""Rolling frames-per-second meter and per-stage timers for the report's performance table."""
from __future__ import annotations

import time
from collections import defaultdict, deque
from contextlib import contextmanager


class FpsMeter:
    def __init__(self, window: int = 30) -> None:
        self._stamps: deque[float] = deque(maxlen=window)

    def tick(self) -> float:
        self._stamps.append(time.perf_counter())
        if len(self._stamps) < 2:
            return 0.0
        return (len(self._stamps) - 1) / (self._stamps[-1] - self._stamps[0])


class StageTimer:
    """Accumulates mean milliseconds per named pipeline stage."""

    def __init__(self) -> None:
        self.events = None
        self._sum: dict[str, float] = defaultdict(float)
        self._n: dict[str, int] = defaultdict(int)

    @contextmanager
    def measure(self, name: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            ms = (time.perf_counter() - t0) * 1000.0
            if self.events is not None:
                self.events.setdefault(name, []).append(ms)
            self._sum[name] += ms
            self._n[name] += 1

    def report(self, reset: bool = False) -> dict[str, float]:
        """Return mean milliseconds per stage; optionally start a fresh measurement window."""
        result = {k: self._sum[k] / self._n[k] for k in self._sum if self._n[k]}
        if reset:
            self._sum.clear()
            self._n.clear()
        return result
