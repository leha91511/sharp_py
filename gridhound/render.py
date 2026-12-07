"""Отрисовка результатов поверх кадра — порт Services/RenderService.cs."""
from __future__ import annotations

import math
import zlib
from enum import IntEnum
from typing import Iterable, List, Optional, Sequence

import cv2
import numpy as np

from .log import LogService
from .models import Detection


class HighlightMode(IntEnum):
    Boxes = 0      # только рамки (как раньше)
    Contours = 1   # только контур маски
    Both = 2       # рамки + контур
    MaskFill = 3   # полупрозрачная заливка маски + контур


def _fill_poly_region(annotated: np.ndarray, poly: np.ndarray, color,
                      x0: int, y0: int, x1: int, y1: int) -> None:
    """Полупрозрачная заливка маски только внутри её собственного прямоугольника.

    Пиксель-в-пиксель совпадает с полнокадровым вариантом (np.zeros/np.full_like/
    addWeighted/np.where по всему кадру), но трогает лишь область полигона: на 4K
    13 объектов стоили ~1.1 с, здесь — единицы-десятки мс. Границы берутся по
    полигону (маска может выходить за bbox детекции), bbox — как страховка.
    """
    h, w = annotated.shape[:2]
    px0, py0 = int(poly[:, 0, 0].min()), int(poly[:, 0, 1].min())
    px1, py1 = int(poly[:, 0, 0].max()), int(poly[:, 0, 1].max())
    bx0 = max(0, min(px0, x0, x1) - 2)
    by0 = max(0, min(py0, y0, y1) - 2)
    bx1 = min(w, max(px1, x0, x1) + 2)
    by1 = min(h, max(py1, y0, y1) + 2)
    if bx1 <= bx0 or by1 <= by0:
        return
    roi = annotated[by0:by1, bx0:bx1]
    if roi.size == 0:
        return
    mask = np.zeros(roi.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [poly - np.array([[bx0, by0]], dtype=np.int32)], 255)
    inside = mask[:, :, None] > 0
    solid = np.empty_like(roi)
    solid[:] = color
    tinted = cv2.addWeighted(roi, 0.62, solid, 0.38, 0)
    np.copyto(roi, tinted, where=inside)


def _dashed_rect(img, x0: int, y0: int, x1: int, y1: int, color, thickness: int = 2,
                 dash: int = 9) -> None:
    """Пунктирный прямоугольник — пометка «бокс восстановлен по треку»."""
    for x in range(x0, x1, dash * 2):
        cv2.line(img, (x, y0), (min(x + dash, x1), y0), color, thickness)
        cv2.line(img, (x, y1), (min(x + dash, x1), y1), color, thickness)
    for y in range(y0, y1, dash * 2):
        cv2.line(img, (x0, y), (x0, min(y + dash, y1)), color, thickness)
        cv2.line(img, (x1, y), (x1, min(y + dash, y1)), color, thickness)


class RenderService:
    # детерминированная палитра по id класса (как в ultralytics); цвета в BGR
    PALETTE = [
        (0, 0, 255), (0, 128, 255), (0, 255, 255),
        (128, 255, 0), (255, 255, 0), (255, 128, 0),
        (255, 0, 0), (180, 0, 180), (80, 80, 255),
        (0, 255, 128),
    ]

    def __init__(self, log_service: Optional[LogService] = None):
        self._log = log_service

    @classmethod
    def _color_for(cls, class_name: Optional[str]):
        # В C# был GetHashCode() (он тоже не стабилен между запусками). Здесь берём
        # zlib.crc32 — стабильный цвет между запусками.
        key = zlib.crc32((class_name or "").encode("utf-8"))
        return cls.PALETTE[key % len(cls.PALETTE)]

    def draw_detections(self, frame_bgr: np.ndarray, detections: Optional[Iterable[Detection]],
                        mode: HighlightMode = HighlightMode.Boxes,
                        render_scale: float = 1.0) -> np.ndarray:
        """Рисует выделение+подписи на КОПИИ кадра (BGR). Вход не мутируется.

        render_scale < 1 — кадр уже уменьшен в это число раз (превью меньше 4K):
        координаты, толщины линий и размер шрифта домножаются на него, поэтому
        картинка выглядит так же, как при полном разрешении. Детекции остаются
        в пикселях исходного кадра.
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return np.zeros((1, 1, 3), dtype=np.uint8)

        s = float(render_scale) if render_scale and render_scale > 0 else 1.0
        annotated = frame_bgr.copy()
        thickness = max(1, int(round(2 * s)))
        font_scale = 0.5 * s if s != 1.0 else 0.5
        font_scale = max(0.2, font_scale)
        pad = max(2, int(round(3 * s)))
        try:
            for d in detections or []:
                color = self._color_for(d.ClassName)
                x, y = d.X * s, d.Y * s
                w, h = d.Width * s, d.Height * s
                line_type = cv2.LINE_8 if d.TrackId is not None else cv2.LINE_AA

                poly = None
                if (mode != HighlightMode.Boxes and d.MaskPolygon is not None and
                        len(d.MaskPolygon) >= 6):
                    pts = []
                    for i in range(len(d.MaskPolygon) // 2):
                        pts.append([int(round(d.MaskPolygon[2 * i] * s)),
                                    int(round(d.MaskPolygon[2 * i + 1] * s))])
                    poly = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)

                if mode == HighlightMode.MaskFill and poly is not None:
                    _fill_poly_region(annotated, poly, color,
                                      int(round(x)), int(round(y)),
                                      int(round(x + w)), int(round(y + h)))

                if poly is not None:
                    cv2.polylines(annotated, [poly], True, color, thickness, cv2.LINE_AA)
                restored = bool(getattr(d, "IsRestored", False))
                # «технический» пунктирный бокс — только когда контура нет вовсе:
                # если контур достроен по рёбрам, второй рамки на кадре быть не должно
                if mode in (HighlightMode.Boxes, HighlightMode.Both) or poly is None:
                    x0, y0 = int(round(x)), int(round(y))
                    x1, y1 = int(round(x + w)), int(round(y + h))
                    # достроенный по треку/рёбрам кадр рисуем так же, как обычную
                    # детекцию: «технических» пунктирных рамок в результате не должно
                    # оставаться (отличие видно по подписи «(track)»)
                    cv2.rectangle(annotated, (x0, y0), (x1, y1), color,
                                  thickness, line_type)

                label = d.ClassName or ""
                if d.SelectionNumber is not None:
                    label = f"S{d.SelectionNumber} " + label
                elif d.TrackId is not None:
                    label += f" [T{d.TrackId}]"
                label += f" {int(round(d.Confidence * 100))}%"
                if restored:
                    # cv2.putText не умеет кириллицу — пишем латиницей,
                    # иначе в кадре вместо пометки будут «?????»
                    label += " (track)"

                (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                                     font_scale, 1)
                xi, yi = int(round(x)), int(round(y))
                tag_y = max(th + baseline + pad, yi)
                cv2.rectangle(annotated, (xi, tag_y - th - baseline - pad),
                              (xi + tw + 2 * pad, tag_y), color, -1)
                cv2.putText(annotated, label, (xi + pad, tag_y - baseline - 1),
                            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 1, cv2.LINE_AA)
        except Exception as ex:  # noqa: BLE001
            if self._log:
                self._log.error(f"Ошибка отрисовки: {ex}")
        return annotated

    DrawDetections = draw_detections
