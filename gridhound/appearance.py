"""Быстрый внешний вид объекта — порт MainViewModel.BuildAppearance.

24x48 кроп бокса -> нормированная гистограмма 4x4x4 (64 бина) по BGR.
Именно эти векторы сравнивает SelectionLogic.AppearanceSimilarity (коэффициент
Бхаттачарьи по корням).
"""
from __future__ import annotations

import numpy as np

from .models import Detection


def build_appearance(frame_bgr: np.ndarray, d: Detection):
    """Вернуть список из 64 float или None, если бокс вырожден/за кадром."""
    if frame_bgr is None or frame_bgr.size == 0:
        return None
    frame_h, frame_w = frame_bgr.shape[:2]
    x = min(max(d.X, 0), frame_w)
    y = min(max(d.Y, 0), frame_h)
    w = max(0, min(d.Width, frame_w - max(0, d.X)))
    h = max(0, min(d.Height, frame_h - max(0, d.Y)))
    if w < 2 or h < 2:
        return None
    roi = frame_bgr[y:y + h, x:x + w]
    if roi.size == 0:
        return None
    import cv2
    small = cv2.resize(roi, (24, 48), interpolation=cv2.INTER_LINEAR)
    # hist[(B/64)*16 + (G/64)*4 + R/64] — та же раскладка, что в C#-версии
    b = (small[:, :, 0].astype(np.int32) // 64)
    g = (small[:, :, 1].astype(np.int32) // 64)
    r = (small[:, :, 2].astype(np.int32) // 64)
    idx = b * 16 + g * 4 + r
    hist = np.bincount(idx.ravel(), minlength=64).astype(np.float64)
    hist /= float(small.shape[0] * small.shape[1])
    return hist.tolist()


BuildAppearance = build_appearance
