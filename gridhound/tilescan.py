"""Точный проход по кадру тайлами (режим «Точность») — надстройка над детектором.

Идея: модель всё равно приводит вход к своим 640×480, поэтому 4K-кадр после ресайза
теряет мелкие объекты. В режиме «Точность» кадр режется на тайлы не крупнее
210×160 исходных пикселей, а в одну инференцию упаковывается мозаика 3×3 (≈630×480 —
ровно вход модели), то есть объекты попадают в сеть почти без уменьшения.

Окна идут с наложением: шаг — `mosaic - 1` тайлов (окна «1,2,3», затем «3,4,5», …),
по строкам и по столбцам. Наложение нужно, чтобы объект на границе сегментов попал
в какое-то окно целиком; детекции, обрезанные искусственной границей тайла,
отбрасываются — иначе на каждом шве появлялись бы «половинки» (та же логика, что
`RoiPolicy.map_crop` применяет к одному кропу).

Модуль не зависит от GUI и от процесса: его использует и рабочий процесс сканирования
(см. `scanner.py`), и тесты.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .models import Detection
from .selection import SelectionLogic

DEFAULT_TILE_W = 210
DEFAULT_TILE_H = 160
DEFAULT_MOSAIC = 3
PAD_COLOR = (114, 114, 114)  # как letterbox в детекторе
EDGE_EPS = 2                 # «касается границы тайла» с точностью до 2 px


@dataclass(frozen=True)
class Window:
    """Одно окно мозаики: смещение в кадре и раскладка тайлов внутри."""

    ox: int
    oy: int
    tile_w: int
    tile_h: int
    cols: int
    rows: int
    canvas_w: int
    canvas_h: int


def _origins(total: int, tile: int, mosaic: int) -> List[int]:
    """Начала окон по одной оси: шаг `mosaic-1` тайлов, последнее окно прижато к краю."""
    if total <= 0 or tile <= 0 or mosaic <= 0:
        return [0]
    span = tile * mosaic
    step = max(tile, tile * (mosaic - 1))  # наложение в один тайл
    origins: List[int] = [0]
    pos = 0
    while pos + span < total:
        nxt = min(pos + step, max(0, total - span))
        if nxt <= pos:  # кадр меньше окна или дальше двигаться некуда
            break
        origins.append(nxt)
        pos = nxt
    return origins


def plan_tiles(width: int, height: int, tile_w: int = DEFAULT_TILE_W,
               tile_h: int = DEFAULT_TILE_H, mosaic: int = DEFAULT_MOSAIC) -> List[Window]:
    """Список окон мозаики, покрывающих кадр с наложением."""
    if width <= 0 or height <= 0:
        return []
    windows: List[Window] = []
    for oy in _origins(height, tile_h, mosaic):
        for ox in _origins(width, tile_w, mosaic):
            cols = max(1, min(mosaic, int(math.ceil((width - ox) / float(tile_w)))))
            rows = max(1, min(mosaic, int(math.ceil((height - oy) / float(tile_h)))))
            windows.append(Window(ox, oy, tile_w, tile_h, cols, rows,
                                  cols * tile_w, rows * tile_h))
    return windows


def compose(window: Window, frame: np.ndarray) -> np.ndarray:
    """Собрать мозаику окна (кадр не меняется). Края вне кадра — серые, как letterbox."""
    canvas = np.empty((window.canvas_h, window.canvas_w, 3), dtype=frame.dtype)
    canvas[:] = PAD_COLOR
    height, width = frame.shape[:2]
    for j in range(window.rows):
        for i in range(window.cols):
            sx = window.ox + i * window.tile_w
            sy = window.oy + j * window.tile_h
            tw = min(window.tile_w, width - sx)
            th = min(window.tile_h, height - sy)
            if tw <= 0 or th <= 0:
                continue
            canvas[j * window.tile_h:j * window.tile_h + th,
                   i * window.tile_w:i * window.tile_w + tw] = frame[sy:sy + th, sx:sx + tw]
    return canvas


def _window_lines(start: int, size: int, total: int) -> List[int]:
    """Границы ОКНА (не тайлов), которые не совпадают с границей кадра.

    Тайлы внутри окна лежат вплотную, поэтому режет объект только край окна;
    наложение окон как раз и нужно, чтобы обрезанный край одного окна увидело другое.
    """
    lines = []
    for line in (start, start + size):
        if 0 < line < total:
            lines.append(line)
    return lines


def _touches(value0: float, value1: float, lines: Sequence[int]) -> bool:
    for line in lines:
        if abs(value0 - line) <= EDGE_EPS or abs(value1 - line) <= EDGE_EPS:
            return True
    return False


def map_window(dets: List[Detection], window: Window, width: int, height: int) -> List[Detection]:
    """Детекции мозаики -> координаты кадра.

    Отбрасываются: попавшие в серую заливку (за кадром) и обрезанные краем окна —
    такие объекты увидит соседнее окно с наложением.
    """
    out: List[Detection] = []
    lines_x = _window_lines(window.ox, window.canvas_w, width)
    lines_y = _window_lines(window.oy, window.canvas_h, height)
    for d in dets:
        if d.Width <= 0 or d.Height <= 0 or not math.isfinite(d.Confidence):
            continue
        x0 = d.X + window.ox
        y0 = d.Y + window.oy
        x1 = x0 + d.Width
        y1 = y0 + d.Height
        if x0 < 0 or y0 < 0 or x1 > width or y1 > height:
            continue  # серая заливка мозаики
        if _touches(x0, x1, lines_x) or _touches(y0, y1, lines_y):
            continue  # разрезан краем окна
        clone = d.copy()
        clone.X, clone.Y = int(round(x0)), int(round(y0))
        clone.Width, clone.Height = int(round(d.Width)), int(round(d.Height))
        clone.FrameWidth, clone.FrameHeight = width, height
        if clone.MaskPolygon:
            # полигон тайла -> координаты кадра (иначе «контур» рисуется не там)
            shifted = list(clone.MaskPolygon)
            for i in range(0, len(shifted) - 1, 2):
                shifted[i] += window.ox
                shifted[i + 1] += window.oy
            clone.MaskPolygon = shifted
        out.append(clone)
    return out


def merge(dets: List[Detection], nms: float = 0.5) -> List[Detection]:
    """Склеить одинаковые объекты из перекрывающихся окон (по классу, жадный NMS)."""
    ordered = sorted(dets, key=lambda d: -d.Confidence)
    keep: List[Detection] = []
    for d in ordered:
        duplicate = False
        for k in keep:
            if k.ClassName != d.ClassName:
                continue
            if SelectionLogic.iou(d.X, d.Y, d.Width, d.Height,
                                  k.X, k.Y, k.Width, k.Height) >= nms:
                duplicate = True
                break
        if not duplicate:
            keep.append(d)
    return keep


def scan_frame(detector, frame: np.ndarray, confidence: float, nms: float,
               tile_w: int = DEFAULT_TILE_W, tile_h: int = DEFAULT_TILE_H,
               mosaic: int = DEFAULT_MOSAIC,
               windows: Optional[List[Window]] = None,
               include_full_frame: bool = True) -> List[Detection]:
    """Прогнать кадр тайлами и вернуть детекции в координатах исходного кадра.

    Окно мозаики по площади равно входу модели (3×3 тайла 210×160 = 630×480),
    поэтому объект крупнее окна в тайлах не виден вообще. Один полнокадровый проход
    (дешевле одного окна) закрывает эту дыру: крупное берём с него, мелкое — с тайлов.
    """
    height, width = frame.shape[:2]
    if windows is None:
        windows = plan_tiles(width, height, tile_w, tile_h, mosaic)
    found: List[Detection] = []
    if include_full_frame:
        for d in detector.detect(frame, confidence, nms):
            clone = d.copy()
            clone.FrameWidth, clone.FrameHeight = width, height
            found.append(clone)
    for window in windows:
        canvas = compose(window, frame)
        dets = detector.detect(canvas, confidence, nms)
        found.extend(map_window(dets, window, width, height))
    return merge(found, nms)


def estimate_inferences(width: int, height: int, tile_w: int = DEFAULT_TILE_W,
                        tile_h: int = DEFAULT_TILE_H, mosaic: int = DEFAULT_MOSAIC) -> int:
    """Сколько инференций потребуется на один кадр — для предупреждения в UI."""
    return len(plan_tiles(width, height, tile_w, tile_h, mosaic))
