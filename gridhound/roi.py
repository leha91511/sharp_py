"""ROI-политика и её расписание — порт Services/RoiPolicy.cs."""
from __future__ import annotations

import math
from typing import List, NamedTuple, Optional, Sequence

from .models import Detection
from .selection import SelectionLogic


class Window(NamedTuple):
    X: int = 0
    Y: int = 0
    Width: int = 0
    Height: int = 0


DEFAULT_WINDOW = Window(0, 0, 0, 0)


def _round_half_even(v: float) -> int:
    """C# Math.Round по умолчанию — к чётному (banker's rounding)."""
    return int(round(v))


class RoiPolicy:
    @staticmethod
    def region(width: int, height: int) -> Window:
        """Нормированный диагностический кроп: фиксированный, не «выученный» горизонт."""
        if width < 640 or height < 480:
            return DEFAULT_WINDOW
        x = _round_half_even(width * 1300.0 / 3840)
        y = _round_half_even(height * 300.0 / 2160)
        w = min(width - x, _round_half_even(width * 1400.0 / 3840))
        h = min(height - y, _round_half_even(height * 950.0 / 2160))
        return Window(x, y, w, h)

    Region = region

    @staticmethod
    def map_crop(crop: Sequence[Detection], region: Window,
                 width: int, height: int) -> List[Detection]:
        """Перевести координаты кропа в координаты исходного кадра."""
        result: List[Detection] = []
        if (region.Width <= 0 or region.Height <= 0 or region.X < 0 or region.Y < 0 or
                region.X + region.Width > width or region.Y + region.Height > height):
            return result
        for d in crop:
            if (not math.isfinite(d.Confidence) or d.Width <= 0 or d.Height <= 0 or
                    d.X < 0 or d.Y < 0 or
                    d.X + d.Width > region.Width or d.Y + d.Height > region.Height):
                continue
            # Искусственные границы кропа — не физические границы источника. Отбрасываем
            # обрезанные объекты, вместо того чтобы уменьшать полную машину/человека и
            # портить его внешний вид.
            if ((region.X > 0 and d.X <= 2) or (region.Y > 0 and d.Y <= 2) or
                    (region.X + region.Width < width and d.X + d.Width >= region.Width - 2) or
                    (region.Y + region.Height < height and d.Y + d.Height >= region.Height - 2)):
                continue
            polygon: List[float] = []
            p = d.MaskPolygon
            if p is not None and len(p) >= 6 and len(p) % 2 == 0 and all(math.isfinite(v) for v in p):
                polygon = [0.0] * len(p)
                for i in range(0, len(p), 2):
                    polygon[i] = min(max(p[i] + region.X, 0), width - 1)
                    polygon[i + 1] = min(max(p[i + 1] + region.Y, 0), height - 1)
            result.append(Detection(
                ClassName=d.ClassName, Confidence=d.Confidence,
                X=d.X + region.X, Y=d.Y + region.Y, Width=d.Width, Height=d.Height,
                FrameWidth=width, FrameHeight=height, MaskPolygon=polygon,
                AnchorIdx=-1, Timestamp=d.Timestamp))
        return result

    MapCrop = map_crop

    @staticmethod
    def merge(full: List[Detection], mapped: List[Detection],
              threshold: float) -> List[Detection]:
        """Слить проход по полному кадру и проход по кропу (class-agnostic NMS)."""
        # OFF/без дополнительных кандидатов: сохраняем прежний порядок и поведение.
        if not mapped:
            return full
        threshold = min(max(threshold, 0.0), 1.0) if math.isfinite(threshold) else .45
        kept: List[Detection] = []
        # OrderByDescending стабилен в .NET: при равной уверенности первым остаётся
        # тот, кто раньше в конкатенации (полный кадр).
        ordered = sorted(list(full) + list(mapped), key=lambda d: d.Confidence, reverse=True)
        for d in ordered:
            if any(SelectionLogic.iou(k.X, k.Y, k.Width, k.Height,
                                      d.X, d.Y, d.Width, d.Height) > threshold
                   for k in kept):
                continue
            kept.append(d)
        return kept

    Merge = merge


class RoiSchedule:
    """Экономия: максимум один дополнительный проход за 0,2 с исходного времени.
    Режим «каждый кадр»: максимум один проход на каждый обработанный кадр."""

    def __init__(self):
        self._last = math.nan
        self._seen = math.nan
        self._frame = -1

    def reset(self) -> None:
        self._last = self._seen = math.nan
        self._frame = -1

    Reset = reset

    def due(self, enabled: bool, video: bool, frame: int, seconds: float,
            preview: bool = False, every_frame: bool = False) -> bool:
        if not enabled:
            self.reset()
            return False
        if not video or preview:
            return True
        # Сломанные/неизвестные часы источника не должны вызывать лишний проход каждый кадр.
        if frame < 0 or not math.isfinite(seconds) or seconds < 0:
            return False
        if math.isfinite(self._seen) and (seconds < self._seen or frame < self._frame):
            self.reset()
        if frame == self._frame and seconds == self._seen:
            return False
        due = every_frame or not math.isfinite(self._last) or seconds - self._last >= .2 - 1e-7
        self._seen = seconds
        self._frame = frame
        if due:
            self._last = seconds
        return due

    Due = due
