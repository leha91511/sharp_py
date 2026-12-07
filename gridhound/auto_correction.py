"""Пауза ради уточнения и автоматические запросы уточнения — порт
Services/CorrectionPauseSession.cs и Services/AutoCorrectionRequests.cs."""
from __future__ import annotations

import math
import uuid
from typing import Set


class CorrectionPauseSession:
    """Владеет ТОЛЬКО паузой, введённой этим уточнением, никогда — состоянием
    транспорта пользователя."""

    def __init__(self):
        self._owns_pause = False
        self._session = 0
        self._source = ""

    def begin(self, enabled: bool, video: bool, playing: bool, paused: bool,
              session: int, source: str) -> bool:
        self.cancel()
        self._owns_pause = bool(enabled and video and playing and not paused)
        self._session = session
        self._source = source or ""
        return self._owns_pause

    Begin = begin

    def finish(self, playing: bool, paused: bool, session: int, source: str) -> bool:
        resume = (self._owns_pause and playing and paused and session == self._session and
                  (source or "").lower() == self._source.lower())
        self.cancel()
        return resume

    Finish = finish

    def cancel(self) -> None:
        self._owns_pause = False
        self._source = ""

    Cancel = cancel


class AutoCorrectionRequests:
    """Максимум один запрос на одно непрерывное «потерян»; часы — секунды источника."""

    def __init__(self):
        self._suppressed: Set[uuid.UUID] = set()

    def observe(self, key, tracked: bool, observed: float, confirmed: float) -> bool:
        if tracked:
            self._suppressed.discard(key)
            return False
        if (not math.isfinite(observed) or not math.isfinite(confirmed) or
                observed - confirmed < 1.0):
            return False
        if key in self._suppressed:
            return False
        self._suppressed.add(key)
        return True

    Observe = observe

    def suppress(self, key) -> None:
        self._suppressed.add(key)

    Suppress = suppress

    def clear(self) -> None:
        self._suppressed.clear()

    Clear = clear
