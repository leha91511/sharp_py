"""Координаты превью -> пиксели источника — порт Services/PreviewCoordinates.cs."""
from __future__ import annotations

import math
from typing import Tuple


class PreviewCoordinates:
    @staticmethod
    def try_map_uniform(x: float, y: float, view_width: float, view_height: float,
                        pixel_width: int, pixel_height: int) -> Tuple[bool, float, float]:
        """Uniform-координаты Image (до LayoutTransform) -> пиксели источника."""
        if (not math.isfinite(x) or not math.isfinite(y) or not math.isfinite(view_width) or
                not math.isfinite(view_height) or view_width <= 0 or view_height <= 0 or
                pixel_width <= 0 or pixel_height <= 0):
            return False, 0.0, 0.0
        scale = min(view_width / pixel_width, view_height / pixel_height)
        ox = (view_width - pixel_width * scale) / 2
        oy = (view_height - pixel_height * scale) / 2
        px = (x - ox) / scale
        py = (y - oy) / scale
        return (0 <= px < pixel_width and 0 <= py < pixel_height), px, py

    TryMapUniform = try_map_uniform
