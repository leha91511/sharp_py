"""Постпроцесс выходов YOLO — порт Services/YoloPostprocess.cs.

Чистая математика без ONNX/OpenCV: определение формата тензора, декодирование
боксов, обратный letterbox в пиксели оригинала, NMS, сборка instance-маски для
seg-моделей.
"""
from __future__ import annotations

import math
from datetime import datetime
from enum import Enum
from typing import Callable, List, Optional, Sequence

import numpy as np

from .models import CocoClasses, Detection


class YoloOutputFormat(Enum):
    Unsupported = 0   # старый YOLOv2 [1,425,13,13] — «месиво», честно не поддерживаем
    End2End = 1       # [1, 300, 6] — экспорт ultralytics с nms=True (x1,y1,x2,y2,score,cls)
    Transposed = 2    # [1, 4+nc, N] — YOLOv8/v11: каналы вперёд, координаты в пикселях входа
    RowMajor = 3      # [1, N, 5+nc] — YOLOv5: строки-анкоры, obj*cls


class RectI:
    __slots__ = ("X0", "Y0", "X1", "Y1")

    def __init__(self, x0: int, y0: int, x1: int, y1: int):
        self.X0, self.Y0, self.X1, self.Y1 = x0, y0, x1, y1

    def __repr__(self) -> str:
        return f"RectI({self.X0},{self.Y0},{self.X1},{self.Y1})"


class Letterbox:
    """Параметры letterbox-преобразования кадра во вход сети."""

    __slots__ = ("Scale", "PadX", "PadY")

    def __init__(self, scale: float, pad_x: float, pad_y: float):
        self.Scale = scale
        self.PadX = pad_x
        self.PadY = pad_y

    def map_cx_cy(self, cx: float, cy: float, w: float, h: float,
                  orig_w: int, orig_h: int):
        """Центр+размер в координатах входа -> (x, y, w, h) оригинала (обрезка по границам)."""
        x0 = (cx - w / 2.0 - self.PadX) / self.Scale
        x1 = (cx + w / 2.0 - self.PadX) / self.Scale
        y0 = (cy - h / 2.0 - self.PadY) / self.Scale
        y1 = (cy + h / 2.0 - self.PadY) / self.Scale

        x = int(math.floor(min(max(x0, 0), orig_w)))
        y = int(math.floor(min(max(y0, 0), orig_h)))
        rx = int(math.ceil(min(max(x1, 0), orig_w)))
        ry = int(math.ceil(min(max(y1, 0), orig_h)))
        ww = rx - x
        hh = ry - y
        ok = ww > 1 and hh > 1
        return ok, x, y, ww, hh

    MapCxCy = map_cx_cy

    def map_xyxy(self, x1n: float, y1n: float, x2n: float, y2n: float,
                 orig_w: int, orig_h: int):
        return self.map_cx_cy((x1n + x2n) / 2.0, (y1n + y2n) / 2.0,
                              abs(x2n - x1n), abs(y2n - y1n), orig_w, orig_h)

    MapXyxy = map_xyxy


def normalize_dims(dims: Optional[Sequence]) -> Optional[List[int]]:
    """Привести размерности из метаданных ONNX к int.

    У экспортов с динамическими осями в shape вместо чисел стоят строки
    ('batch', 'height', ...) или None. Такие оси помечаем -1, чтобы формат можно
    было распознать: реальные размеры всё равно берутся из самого тензора.
    """
    if not dims:
        return None
    out: List[int] = []
    for d in dims:
        if isinstance(d, (int, np.integer)):
            out.append(int(d))
        elif isinstance(d, float) and float(d).is_integer():
            out.append(int(d))
        else:
            out.append(-1)
    return out


def detect_format(dims: Optional[Sequence]) -> YoloOutputFormat:
    """Определить формат выхода по размерностям тензора (динамические оси -> -1)."""
    dims = normalize_dims(dims)
    if dims is None or len(dims) != 3 or dims[0] not in (1, -1):
        return YoloOutputFormat.Unsupported
    a, b = dims[1], dims[2]
    if a < 0 or b < 0:
        # Динамическая ось: форму знает только сам тензор. Такой выход считаем
        # потенциально совместимым — реальную проверку сделает decode().
        return YoloOutputFormat.Transposed
    if b == 6 and a >= 10:
        return YoloOutputFormat.End2End           # [1,300,6]
    if 5 <= a <= 320 and b > a:
        return YoloOutputFormat.Transposed        # [1,84,8400], [1,135,17640]...
    if 5 <= b <= 320 and a > b:
        return YoloOutputFormat.RowMajor          # [1,25200,85]...
    return YoloOutputFormat.Unsupported


DetectFormat = detect_format


def _new(x: int, y: int, w: int, h: int, conf: float, cls: int,
         class_name: Callable[[int], str]) -> Detection:
    return Detection(
        ClassName=class_name(cls) if class_name is not None else f"class_{cls}",
        Confidence=conf, X=x, Y=y, Width=w, Height=h, Timestamp=datetime.now(),
    )


def apply_nms(boxes: List[Detection], nms_threshold: float) -> List[Detection]:
    """Жадный NMS по IoU, class-agnostic (у YOLO на один анкор — один класс)."""
    if not boxes:
        return boxes if boxes is not None else []
    ordered = sorted(boxes, key=lambda b: b.Confidence, reverse=True)
    result: List[Detection] = []
    for box in ordered:
        if any(calc_iou(box, kept) > nms_threshold for kept in result):
            continue
        result.append(box)
    return result


ApplyNms = apply_nms


def calc_iou(a: Detection, b: Detection) -> float:
    xi1 = max(a.X, b.X)
    yi1 = max(a.Y, b.Y)
    xi2 = min(a.X + a.Width, b.X + b.Width)
    yi2 = min(a.Y + a.Height, b.Y + b.Height)
    inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    uni = a.Width * a.Height + b.Width * b.Height - inter
    return inter / uni if uni > 0 else 0.0


CalcIou = calc_iou


def decode(data, dims: Sequence[int], orig_w: int, orig_h: int, lb: Letterbox,
           conf_thresh: float, nms_thresh: float,
           class_name: Callable[[int], str] = CocoClasses.get_class_name,
           classes_override: int = 0) -> List[Detection]:
    """Декодирование + NMS. ``class_name(id)`` — человекочитаемое имя класса."""
    if data is None or dims is None:
        return []
    arr = np.asarray(data, dtype=float).ravel()
    # classes_override > 0 — seg-модель: реальных классов N, а строк 4+N+32
    # (32 последние — коэффициенты маски, НЕ классы).
    with_coeffs = bool(classes_override > 0 and len(dims) == 3 and
                       dims[1] == 4 + classes_override + 32)
    raw: List[Detection] = []
    fmt = detect_format(dims)

    if fmt == YoloOutputFormat.Transposed:
        nc = classes_override if classes_override > 0 else dims[1] - 4
        n = dims[2]
        # быстрый пре-фильтр пустых анкор (у ultralytics score=0 в padded-выходе)
        scores = arr[(4) * n:(4 + nc) * n].reshape(nc, n) if nc > 0 else np.zeros((0, n))
        best_per_anchor = scores.max(axis=0) if nc > 0 else np.full(n, -1.0)
        for i in range(n):
            best = float(best_per_anchor[i])
            if best < conf_thresh:
                continue
            best_c = int(scores[:, i].argmax())
            cx = float(arr[i])
            cy = float(arr[n + i])
            w = float(arr[2 * n + i])
            h = float(arr[3 * n + i])
            if w <= 0 or h <= 0:
                continue
            ok, x, y, ww, hh = lb.map_cx_cy(cx, cy, w, h, orig_w, orig_h)
            if ok:
                d = _new(x, y, ww, hh, best, best_c, class_name)
                if with_coeffs:
                    d.AnchorIdx = i  # пригодится для построения маски
                raw.append(d)

    elif fmt == YoloOutputFormat.RowMajor:
        n = dims[1]
        nc = dims[2] - 5
        for i in range(n):
            o = i * (nc + 5)
            obj = float(arr[o + 4])
            if obj < conf_thresh * 0.5:
                continue  # грубый пре-фильтр
            cls_scores = arr[o + 5:o + 5 + nc]
            best_c = int(cls_scores.argmax())
            best = float(cls_scores[best_c])
            conf = obj * best
            if conf < conf_thresh:
                continue
            cx, cy, w, h = (float(arr[o]), float(arr[o + 1]),
                            float(arr[o + 2]), float(arr[o + 3]))
            if w <= 0 or h <= 0:
                continue
            ok, x, y, ww, hh = lb.map_cx_cy(cx, cy, w, h, orig_w, orig_h)
            if ok:
                raw.append(_new(x, y, ww, hh, conf, best_c, class_name))

    elif fmt == YoloOutputFormat.End2End:
        n = dims[1]
        for i in range(n):
            o = i * 6
            conf = float(arr[o + 4])
            if conf < conf_thresh:
                continue
            best_c = int(arr[o + 5])
            ok, x, y, ww, hh = lb.map_xyxy(float(arr[o]), float(arr[o + 1]),
                                           float(arr[o + 2]), float(arr[o + 3]),
                                           orig_w, orig_h)
            if ok:
                raw.append(_new(x, y, ww, hh, conf, best_c, class_name))

    else:
        return []  # Unsupported — честный пустой список вместо «мусора»

    return apply_nms(raw, nms_thresh)


Decode = decode


def build_instance_mask(out0, dims0: Sequence[int], proto, dims_p: Sequence[int],
                        anchor_idx: int, net_size: int, crop: RectI,
                        threshold: float = 0.5) -> np.ndarray:
    """Маска объекта из seg-ветки (чистая математика, без OpenCV).

    По 32 mask-коэффициентам анкорса и proto-базису собираем бинарную маску в
    пространстве маски (вход/4): ``sigmoid(coeff·proto) > threshold``; всё вне
    прямоугольника бокса обнуляется.
    """
    if out0 is None or proto is None or dims0 is None or dims_p is None:
        return np.zeros(0, dtype=float)
    if len(dims0) != 3 or len(dims_p) != 4:
        return np.zeros(0, dtype=float)

    nc = dims0[1] - 4 - 32
    n = dims0[2]
    mh, mw = dims_p[2], dims_p[3]
    mask = np.zeros(mh * mw, dtype=np.float32)
    if nc < 1 or anchor_idx < 0 or anchor_idx >= n or mh <= 0 or mw <= 0:
        return mask

    o0 = np.asarray(out0, dtype=float).ravel()
    p = np.asarray(proto, dtype=float).ravel()

    coeff_base = (4 + nc) * n
    coeff = np.array([o0[coeff_base + k * n + anchor_idx] for k in range(32)], dtype=float)

    # sigmoid(s) > t  <=>  s > ln(t/(1-t));  t>=1 — никогда
    inv = math.inf if threshold >= 1.0 else math.log(threshold / (1.0 - threshold))
    scale = max(1, net_size // mw)
    cx0 = max(0, crop.X0 // scale)
    cy0 = max(0, crop.Y0 // scale)
    cx1 = min(mw, (crop.X1 + scale - 1) // scale)
    cy1 = min(mh, (crop.Y1 + scale - 1) // scale)
    if cx1 <= cx0 or cy1 <= cy0:
        return mask

    proto3 = p.reshape(32, mh, mw)
    region = np.einsum("k,khw->hw", coeff, proto3[:, cy0:cy1, cx0:cx1])
    mask.reshape(mh, mw)[cy0:cy1, cx0:cx1] = np.where(region > inv, 1.0, 0.0)
    return mask


BuildInstanceMask = build_instance_mask
