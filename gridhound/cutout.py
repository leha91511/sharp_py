"""Вырезание выбранных объектов из видео: пиксели объекта заменяются чёрным.

Граница объекта уточняется детектором Кэнни. Классический сценарий Кэнни
начинается с гауссова размытия — на ночном видео оно съедает слабые кромки,
поэтому подготовка другая: гамма-коррекция (вытянуть тени), двусторонний
фильтр (шум вниз, перепад на границе сохраняется) и адаптивная локальная
нормировка CLAHE (один порог работает и в тени, и на свету). Рёбра считаются
только внутри бокса объекта (с небольшим запасом), поэтому шум всего кадра на
результат не влияет.

Дальше: рёбра — барьер -> замыкание -> крупнейший замкнутый контур внутри
бокса -> заливка. Если контур не нашёлся (объект сливается с фоном), вырезаем
бокс целиком — «вырезать то, что есть». Маска сегментации, если она есть,
служит страховкой: она площадь объекта знает точно, Кэнни её только уточняет.
"""
from __future__ import annotations

import math
import os
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from .file_source import FileSourceService
from .log import LogService
from .models import Detection

# --------------------------------------------------------------- рёбра (Кэнни)
# Классический сценарий Кэнни начинается с гауссова размытия. На ночном ролике
# оно не годится: вместе с шумом уходят и слабые кромки обрезанного краем
# объекта, по которым только и можно понять, что он ещё в кадре. Поэтому
# подготовка кадра другая:
#   1) гамма-коррекция — вытягивает детали из теней;
#   2) двусторонний фильтр — давит шум, но сохраняет перепад на границе;
#   3) адаптивная локальная нормировка (CLAHE) — убирает неравномерность
#      освещения, из-за которой один порог не работает и в тени, и на свету.
# Дальше — сам Кэнни (собель + подавление не-максимумов + гистерезис) без
# предварительного размытия: сглаживание уже сделано двусторонним фильтром.
GAMMA = 0.60                 # < 1 — светлее тени
BILATERAL_D = 5
BILATERAL_SIGMA_COLOR = 50.0
BILATERAL_SIGMA_SPACE = 5.0
CLAHE_CLIP = 2.0
CLAHE_GRID = (8, 8)
CLAHE_MIN_STD = 6.0          # ниже этого в кадре нечего вытягивать (ровный фон)


def to_gray(frame: np.ndarray) -> np.ndarray:
    """Кадр (BGR или серый) в серый uint8."""
    if frame is None or getattr(frame, "size", 0) == 0:
        return np.zeros((1, 1), np.uint8)
    if frame.ndim == 3:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return frame


def gamma_correct(gray: np.ndarray, gamma: float = GAMMA) -> np.ndarray:
    """Гамма-коррекция 8-битного серого (гамма < 1 поднимает тени)."""
    if gray is None or gray.size == 0 or gamma <= 0 or abs(gamma - 1.0) < 1e-6:
        return gray
    table = (255.0 * (np.arange(256) / 255.0) ** float(gamma)).astype(np.uint8)
    return cv2.LUT(gray if gray.dtype == np.uint8 else gray.astype(np.uint8), table)


def prepare_for_canny(frame: np.ndarray, gamma: float = GAMMA) -> np.ndarray:
    """Кадр под Кэнни: гамма, адаптивная нормировка, двусторонний фильтр.

    Порядок важен: адаптивная нормировка вытягивает и шум в ровных местах
    (асфальт, стена), поэтому двусторонний фильтр идёт последним — он давит
    этот шум, а перепад на границе объекта держит. Если в кадре нечего
    нормировать (совсем ровный фон), CLAHE пропускается.
    """
    gray = to_gray(frame)
    if gray.size == 0:
        return gray
    out = gamma_correct(gray, gamma)
    if float(out.std()) >= CLAHE_MIN_STD:
        clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_GRID)
        out = clahe.apply(out)
    return cv2.bilateralFilter(out, BILATERAL_D, BILATERAL_SIGMA_COLOR,
                               BILATERAL_SIGMA_SPACE)


def canny_thresholds(prepared: np.ndarray, low_share: float = 0.40) -> Tuple[float, float]:
    """Пороги Кэнни по самому кадру: сильные кромки — верхний перцентиль.

    Фиксированные пороги на ночном ролике не живут: в тени все кромки слабые,
    на свету — все сильные. Верхний порог берём по 95-му перцентилю магнитуды
    Собеля, нижний — его доля (гистерезис).
    """
    gx = cv2.Sobel(prepared, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(prepared, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    if mag.size == 0:
        return 30.0, 90.0
    high = float(np.clip(np.percentile(mag, 95), 24.0, 220.0))
    low = float(max(8.0, high * low_share))
    return low, high


def canny_edges(frame: np.ndarray, low: Optional[float] = None,
                high: Optional[float] = None,
                prepared: bool = False) -> np.ndarray:
    """Бинарная карта рёбер Кэнни (0/255) по подготовленному кадру."""
    src = frame if prepared else prepare_for_canny(frame)
    if src is None or src.size == 0:
        return np.zeros((1, 1), np.uint8)
    if low is None or high is None:
        low, high = canny_thresholds(src)
    return cv2.Canny(src, float(low), float(high), apertureSize=3, L2gradient=True)


def _clamp_box(det: Detection, width: int, height: int, pad: int):
    x = int(round(det.X)) - pad
    y = int(round(det.Y)) - pad
    w = int(round(det.Width)) + 2 * pad
    h = int(round(det.Height)) + 2 * pad
    x = max(0, min(width - 1, x))
    y = max(0, min(height - 1, y))
    w = max(1, min(width - x, w))
    h = max(1, min(height - y, h))
    return x, y, w, h


def _polygon_mask(polygon: Sequence[float], width: int, height: int) -> Optional[np.ndarray]:
    if not polygon or len(polygon) < 6:
        return None
    pts = np.array([[int(round(polygon[i])), int(round(polygon[i + 1]))]
                    for i in range(0, len(polygon) - 1, 2)], dtype=np.int32)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 255)
    return mask.astype(bool)


def refine_object_mask(frame_bgr: np.ndarray, det: Detection, pad: int = 8,
                       grow: int = 6) -> np.ndarray:
    """Маска объекта внутри его бокса (bool HxW, координаты кадра).

    Как уточняется граница:
      1. внутри бокса (с запасом `pad`) считаются рёбра Кэнни;
      2. по Оцу выделяются «барьеры» — сильные края, они раздуваются, чтобы
         контур объекта был замкнутым;
      3. свободное от барьеров место разбивается на связные области, берутся те,
         что накрывают затравку (маску сегментации, а без неё — центр бокса);
      4. дырки внутри заливаются, результат остаётся в пределах бокса.

    Маска сегментации, если есть, служит затравкой и границей «насколько можно
    расти»: она знает площадь объекта, Кэнни уточняет её края. Если масок нет
    (например, результаты скана) — работают чистые рёбра Кэнни; если и они не дали
    контура, режется бокс: «вырезать то, что есть».
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return np.zeros((1, 1), dtype=bool)
    height, width = frame_bgr.shape[:2]
    box_x = max(0, int(round(det.X)))
    box_y = max(0, int(round(det.Y)))
    box_x2 = min(width, box_x + max(1, int(round(det.Width))))
    box_y2 = min(height, box_y + max(1, int(round(det.Height))))
    if box_x2 <= box_x or box_y2 <= box_y:
        return np.zeros((height, width), dtype=bool)
    pad = max(0, int(pad))
    crop_x = max(0, box_x - pad)
    crop_y = max(0, box_y - pad)
    crop_w = min(width - crop_x, (box_x2 - box_x) + 2 * pad)
    crop_h = min(height - crop_y, (box_y2 - box_y) + 2 * pad)
    crop = frame_bgr[crop_y:crop_y + crop_h, crop_x:crop_x + crop_w]
    if crop.size == 0:
        return _fallback_mask(det, width, height)

    # барьер — рёбра Кэнни по подготовленному кропу (гамма + двусторонний +
    # адаптивная нормировка), без гауссова размытия
    edges = canny_edges(crop)
    if not edges.any():
        return _fallback_mask(det, width, height)
    barrier = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)

    regions, labels = cv2.connectedComponents((barrier == 0).astype(np.uint8), connectivity=4)

    seed = np.zeros((crop_h, crop_w), np.uint8)
    poly = _polygon_mask(det.MaskPolygon, width, height) if det.MaskPolygon else None
    if poly is not None:
        seed = poly[crop_y:crop_y + crop_h, crop_x:crop_x + crop_w].astype(np.uint8)
    if seed.sum() == 0:   # затравка — центр бокса
        half = max(2, int(min(det.Width, det.Height) * 0.15))
        cx = (box_x - crop_x) + int(det.Width) // 2
        cy = (box_y - crop_y) + int(det.Height) // 2
        cv2.rectangle(seed, (max(0, cx - half), max(0, cy - half)),
                      (min(crop_w - 1, cx + half), min(crop_h - 1, cy + half)), 1, -1)
        poly = None
    if not seed.any():
        return _fallback_mask(det, width, height)

    counts = np.bincount(labels[seed > 0], minlength=regions)
    counts[0] = 0
    keep = np.isin(labels, np.where(counts > 0.03 * float(seed.sum()))[0]).astype(np.uint8)
    if not keep.any():
        return _fallback_mask(det, width, height)

    contours, _ = cv2.findContours(keep, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(keep)
    cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)
    filled = cv2.morphologyEx(filled, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    if poly is not None:
        # край объекта берём из затравки, а Кэнни может лишь немного расширить его
        allow = cv2.dilate(seed, np.ones((2 * max(1, int(grow)) + 1,) * 2, np.uint8))
        merged = np.maximum(seed, filled & allow)
    else:
        merged = filled

    mask = np.zeros((height, width), np.uint8)
    mask[crop_y:crop_y + crop_h, crop_x:crop_x + crop_w] = merged * 255
    limit = np.zeros((height, width), np.uint8)
    cv2.rectangle(limit, (crop_x, crop_y), (min(width - 1, crop_x + crop_w - 1),
                                            min(height - 1, crop_y + crop_h - 1)), 1, -1)
    return (mask.astype(bool) & limit.astype(bool))


RefineObjectMask = refine_object_mask


def _fallback_mask(det: Detection, width: int, height: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=bool)
    x = max(0, int(round(det.X)))
    y = max(0, int(round(det.Y)))
    x2 = min(width, x + max(1, int(round(det.Width))))
    y2 = min(height, y + max(1, int(round(det.Height))))
    if x2 > x and y2 > y:
        mask[y:y2, x:x2] = True
    return mask


def blackout(frame_bgr: np.ndarray, detections: Iterable[Detection],
             pad: int = 8) -> np.ndarray:
    """Кадр с вырезанными объектами (чёрная заливка). Вход не мутируется."""
    out = frame_bgr.copy()
    for det in detections or []:
        mask = refine_object_mask(out, det, pad=pad)
        if mask.size == out.shape[0] * out.shape[1]:
            out[mask] = 0
    return out


Blackout = blackout


def group_by_frame(detections: Iterable[Detection],
                   track_ids: Set[int]) -> Dict[int, List[Detection]]:
    """Кадр -> объекты из указанных треков (для вырезания по всей серии кадров)."""
    frames: Dict[int, List[Detection]] = {}
    for det in detections or []:
        if det.TrackId is None or det.TrackId not in track_ids:
            continue
        if det.FrameIndex is None or det.FrameIndex < 0:
            continue
        frames.setdefault(int(det.FrameIndex), []).append(det)
    return frames


GroupByFrame = group_by_frame


def cut_video(source_path: str, out_path: str, frames: Dict[int, List[Detection]],
              log: Optional[LogService] = None, progress=None,
              stop=None, pad: int = 8) -> int:
    """Записать видео, в котором перечисленные объекты залиты чёрным.

    `frames` — результат `group_by_frame`: на кадрах без объектов кадр пишется
    как есть, поэтому вырезание идёт «по всей последовательности», где объект
    был найден. Возвращает число записанных кадров.
    """
    log = log or LogService()
    if os.path.abspath(out_path) == os.path.abspath(source_path):
        raise ValueError("Нельзя писать результат поверх исходного видео")

    source = FileSourceService(log)
    writer: Optional[cv2.VideoWriter] = None
    written = 0
    cut_frames = 0
    try:
        opened = source.open_video(source_path)
        if not opened:
            raise RuntimeError("Не удалось открыть видео")
        frame_count, _fps, _w, _h = opened
        fps = source.ExactFps or 25.0
        source.seek_frame(0)
        avi = os.path.splitext(out_path)[1].lower() == ".avi"
        codec_ids = ["MJPG"] if avi else ["mp4v", "avc1"]

        processed = 0
        while True:
            if stop is not None and stop.is_set():
                log.warn(f"Вырезание остановлено: записано {written} кадров")
                break
            fd = source.read_next_frame()
            if fd is None:
                break
            frame = fd.Frame
            if frame is None or frame.size == 0:
                continue
            objects = frames.get(int(fd.FrameIndex)) or []
            if objects:
                frame = blackout(frame, objects, pad=pad)
                cut_frames += 1
            if writer is None:
                height, width = frame.shape[:2]
                for codec in codec_ids:
                    candidate = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*codec),
                                                fps, (width, height), True)
                    if candidate.isOpened():
                        writer = candidate
                        log.info(f"Вырезание: кодек {codec}, {width}x{height} @ {fps:.3g} fps")
                        break
                    candidate.release()
                    if os.path.exists(out_path):
                        try:
                            os.remove(out_path)
                        except OSError:
                            pass
                if writer is None:
                    raise RuntimeError("Ни один видео-кодек не открылся (mp4v/avc1/MJPG)")
            writer.write(frame)
            written += 1
            processed += 1
            if progress:
                progress(processed, max(frame_count, processed + 1))

        if written == 0:
            if os.path.exists(out_path):
                try:
                    os.remove(out_path)
                except OSError:
                    pass
            raise RuntimeError("Не записано ни одного кадра — пустой файл удалён")
        log.info(f"Вырезание готово: {written} кадров, объектов на {cut_frames} кадрах")
        return written
    finally:
        if writer is not None:
            writer.release()
        source.close()


CutVideo = cut_video
