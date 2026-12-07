"""Тайминг источника — порт Services/SourceTiming.cs.

Предпочитаем PTS источника; если бэкенд повторяет/не отдаёт его — считаем по
прошедшим кадрам и FPS.
"""
from __future__ import annotations

import math


class SourceTiming:
    def __init__(self):
        self._previous = math.nan
        self._frame = -1

    def reset(self) -> None:
        self._previous = math.nan
        self._frame = -1

    Reset = reset

    def resolve_milliseconds(self, frame: int, pts: float, fps: float) -> float:
        if frame <= self._frame:
            self.reset()  # явный seek/переоткрытие, а не истёкшее воспроизведение
        valid = (math.isfinite(pts) and pts >= 0 and
                 (not math.isfinite(self._previous) or pts > self._previous))
        if not valid or (frame > 0 and pts == 0):
            if not math.isfinite(fps) or fps <= 0:
                return math.nan
            pts = (self._previous + (frame - self._frame) * 1000.0 / fps
                   if math.isfinite(self._previous) else frame * 1000.0 / fps)
        self._previous = pts
        self._frame = frame
        return pts

    ResolveMilliseconds = resolve_milliseconds
