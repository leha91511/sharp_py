"""Профиль воспроизведения: где именно теряется время.

Жалоба: «в середине видео GUI подтормаживает, хотя сохранённый файл в обычном
плеере играет ровно». Чтобы не гадать, копим по каждому кадру три величины и
раз в ~2 секунды пишем в лог сводку:

  * `gap`     — интервал между кадрами, пришедшими из помпы (декод + темп);
  * `preview` — отрисовка превью в UI-потоке (масштаб + PhotoImage);
  * `detect`  — инференс для кадра (поток детекции).

Если в середине ролика растёт `gap` — виноват декодер/темп, если `preview` —
UI, если `detect` — модель не успевает за FPS.
"""
from __future__ import annotations

import threading
import time
from typing import Dict, List, Optional

NAMES = ("gap", "preview", "detect")


class PlaybackProfiler:
    def __init__(self, period_s: float = 2.0):
        self.period_s = period_s
        self._lock = threading.Lock()
        self._values: Dict[str, List[float]] = {n: [] for n in NAMES}
        self._last_report = time.perf_counter()
        self._frames = 0

    def add(self, name: str, milliseconds: float) -> None:
        if name not in self._values:
            return
        with self._lock:
            self._values[name].append(float(milliseconds))
            if name == "gap":
                self._frames += 1

    def take(self, force: bool = False) -> Optional[str]:
        """Сводка за период (или None, если период ещё не прошёл)."""
        now = time.perf_counter()
        with self._lock:
            if not force and now - self._last_report < self.period_s:
                return None
            snapshot = {n: self._values[n] for n in NAMES}
            frames = self._frames
            self._values = {n: [] for n in NAMES}
            self._frames = 0
            self._last_report = now
        pieces = [f"кадров {frames}"]
        for name in NAMES:
            values = snapshot[name]
            if not values:
                continue
            avg = sum(values) / len(values)
            pieces.append(f"{name} ср {avg:.1f} / макс {max(values):.0f} мс (n={len(values)})")
        if len(pieces) == 1:
            return None
        return "профиль: " + ", ".join(pieces)

    def reset(self) -> None:
        with self._lock:
            self._values = {n: [] for n in NAMES}
            self._frames = 0
            self._last_report = time.perf_counter()
