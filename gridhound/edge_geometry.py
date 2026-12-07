"""Геометрия видимых обрезков у границы кадра — порт Services/EdgeGeometry.cs.

Только видимые фрагменты у границы; предсказанный бокс никогда не создаётся.
"""
from __future__ import annotations

import math
from typing import Iterable, Optional, Tuple


class EdgeGeometry:
    @staticmethod
    def _valid(d) -> bool:
        return (d.FrameWidth > 0 and d.FrameHeight > 0 and
                d.Width > 0 and d.Height > 0 and d.X >= 0 and d.Y >= 0 and
                d.X + d.Width <= d.FrameWidth and d.Y + d.Height <= d.FrameHeight)

    @staticmethod
    def touches(d) -> bool:
        return d is not None and EdgeGeometry._valid(d) and (
            d.X <= 2 or d.Y <= 2 or
            d.X + d.Width >= d.FrameWidth - 2 or d.Y + d.Height >= d.FrameHeight - 2)

    Touches = touches

    @staticmethod
    def try_match(previous, current, full_width: int, full_height: int, gap: float
                  ) -> Tuple[bool, float]:
        """Может ли ``current`` быть обрезанным продолжением ``previous``.

        Возвращает (подходит, score).
        """
        score = 0.0
        if (not EdgeGeometry._valid(previous) or not EdgeGeometry._valid(current) or
                previous.FrameWidth != current.FrameWidth or
                previous.FrameHeight != current.FrameHeight or
                previous.ClassName != current.ClassName or
                not math.isfinite(gap) or gap <= 0 or gap > .6 or
                full_width < 8 or full_height < 8 or
                full_width > current.FrameWidth * .6 or full_height > current.FrameHeight * .6):
            return False, score
        left = current.X <= 2 and previous.X <= full_width * .75
        right = (current.X + current.Width >= current.FrameWidth - 2 and
                 previous.X + previous.Width >= current.FrameWidth - full_width * .75)
        top = current.Y <= 2 and previous.Y <= full_height * .75
        bottom = (current.Y + current.Height >= current.FrameHeight - 2 and
                  previous.Y + previous.Height >= current.FrameHeight - full_height * .75)
        if not (left or right or top or bottom):
            return False, score
        wr = current.Width / full_width
        hr = current.Height / full_height
        if (wr < (.15 if (left or right) else .55) or wr > 1.3 or
                hr < (.15 if (top or bottom) else .55) or hr > 1.3):
            return False, score
        # Только обрезка объясняет сильное уменьшение: противоположная ось остаётся ограниченной.
        dx = abs(current.X + current.Width / 2.0 - previous.X - previous.Width / 2.0) / full_width
        dy = abs(current.Y + current.Height / 2.0 - previous.Y - previous.Height / 2.0) / full_height
        limit = min(1.5, .65 + 1.5 * gap)
        if dx > limit or dy > limit:
            return False, score
        score = min(max(1 - .35 * (dx + dy), .35), 1.0)
        return True, score

    TryMatch = try_match

    @staticmethod
    def isolated(d, observations: Iterable, full_width: int, full_height: int) -> bool:
        from .selection import SelectionLogic

        for other in observations:
            if other is d or d.ClassName != other.ClassName:
                continue
            dx = abs(d.X + d.Width / 2.0 - other.X - other.Width / 2.0)
            dy = abs(d.Y + d.Height / 2.0 - other.Y - other.Height / 2.0)
            if (SelectionLogic.iou(d.X, d.Y, d.Width, d.Height,
                                   other.X, other.Y, other.Width, other.Height) > .05 or
                    (dx < full_width * .65 and dy < full_height * .65)):
                return False
        return True

    Isolated = isolated
