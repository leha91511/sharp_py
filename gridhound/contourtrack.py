"""Протягивание контура объекта по соседним кадрам.

Зачем. Детектор теряет объект раньше, чем тот физически уходит из кадра: у края
остаётся полоска в несколько пикселей, которую модель не видит, а внутри трека
случаются провалы на 1–3 кадра. Прежний `borderwalk` достраивал такие кадры по
боксу (прогноз скорости + проверки «кромка в полосе сильнее фона»). После
перехода на Кэнни это стало лишним: контур объекта виден на кадре целиком, и его
можно просто **перенести** на соседний кадр.

Как переносится:

1. **оптический поток** (DIS, OpenCV) между подготовленными кадрами — та же
   подготовка, что и для Кэнни (гамма + CLAHE + двусторонний фильтр);
2. **перенос маски** по потоку: форма объекта сохраняется сама, прогноза бокса
   нет вообще;
3. **подтяжка к кромкам**: каждая точка контура переезжает на ближайшую кромку
   Кэнни в пределах `snap_band` пикселей (одна карта расстояний на кадр, а не
   перебор окрестностей), затем контур сглаживается по кругу;
4. **проверки «тот же объект»**: площадь не скачет за один кадр, отпечаток
   объекта (нормированный кроп по контуру) не меняется больше порога, контур
   лежит на кромках;
5. **остановка**: площадь упала ниже `min_area_share` от исходной (объект ушёл),
   выросла в `max_grow` раза (поток переехал на соседний объект), сменился
   отпечаток или контур перестал лежать на кромках.

Доискивание идёт в обе стороны и **прекращается на первом кадре с настоящей
детекцией** модели: уже найденную последовательность не уточняем, а ищем от её
края. Провал внутри трека закрывается тем же движком — от кадра с детекцией до
следующего кадра с детекцией.

Проход идёт **по кадрам, а не по трекам**: подготовка кадра, кромки Кэнни и
карта расстояний считаются один раз на кадр и достаются всем активным контурам.
Иначе 40 треков заново готовили бы одни и те же кадры.

Две волны: вперёд (к концу видео) и назад (к началу). В каждой волне поток
считается один раз на пару соседних кадров.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from . import cutout
from .borderwalk import BorderWalkReport
from .models import Detection


@dataclass
class ContourOptions:
    """Настройки протягивания контура."""

    enabled: bool = True
    max_frames: int = 24          # сколько кадров тянуть в одну сторону
    flow_preset: str = "fast"     # DIS: ultrafast / fast / medium
    snap_band: int = 4            # насколько точка контура может «переехать» на кромку
    snap_smooth: int = 5          # сглаживание контура по кругу, точек
    min_area_share: float = 0.01  # видимая площадь < 1 % исходной — объект ушёл
    max_grow: float = 1.60        # площадь выросла в 1.6 раза — это уже другой объект
    max_step_grow: float = 1.30   # за один кадр площадь не может так вырасти
    min_side: int = 3             # контур меньше этого — мусор
    min_points: int = 4           # меньше вершин — не контур
    min_support: float = 0.12     # доля точек контура, лежащих на кромке Кэнни
    min_continuity: float = 0.50  # NCC с предыдущим принятым кадром
    strikes: int = 3              # сколько кадров подряд можно провалить
    max_gap: int = 24             # провал внутри трека длиннее — не закрываем
    approx_eps: float = 1.5       # упрощение контура, px


# ------------------------------------------------------------------ геометрия
def mask_from_polygon(polygon: Sequence[float], height: int, width: int) -> np.ndarray:
    mask = np.zeros((height, width), np.uint8)
    if polygon is None or len(polygon) < 6:
        return mask
    pts = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
    cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 255)
    return mask


def polygon_from_mask(mask: np.ndarray, approx_eps: float = 1.5) -> Optional[List[float]]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    big = max(contours, key=cv2.contourArea)
    big = cv2.approxPolyDP(big, approx_eps, True)
    if len(big) < 3:
        return None
    out: List[float] = []
    for point in big.reshape(-1, 2):
        out.append(float(point[0]))
        out.append(float(point[1]))
    return out


def warp_mask(mask: np.ndarray, flow: np.ndarray, backward: bool) -> np.ndarray:
    """Перенести маску по потоку.

    Маска берётся с предыдущего кадра волны; `flow` посчитан от `a` к `b`.
    Волна «вперёд»: маска на `a`, идём к `b` (backward=False).
    Волна «назад»: маска на `b`, идём к `a` (backward=True).
    """
    height, width = mask.shape[:2]
    gx, gy = np.meshgrid(np.arange(width, dtype=np.float32),
                         np.arange(height, dtype=np.float32))
    if backward:
        map_x, map_y = gx + flow[..., 0], gy + flow[..., 1]
    else:
        map_x, map_y = gx - flow[..., 0], gy - flow[..., 1]
    return cv2.remap(mask, map_x, map_y, cv2.INTER_NEAREST,
                     borderMode=cv2.BORDER_REPLICATE)


def nearest_edge_maps(edges: np.ndarray):
    """Для каждого пикселя — расстояние до ближайшей кромки и её координаты."""
    inverse = np.where(edges > 0, 0, 255).astype(np.uint8)
    dist, labels = cv2.distanceTransformWithLabels(
        inverse, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(edges)
    table = np.zeros((int(labels.max()) + 1, 2), np.int32)
    if xs.size:
        table[labels[ys, xs]] = np.stack([xs, ys], axis=1)
    return dist, labels, table


def snap_to_edges(mask: np.ndarray, nearest, band: int,
                  smooth: int) -> Tuple[np.ndarray, float]:
    """Подтянуть границу маски к кромкам Кэнни.

    Возвращает (маска после подтяжки, доля точек контура, нашедших кромку).
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return mask, 0.0
    points = max(contours, key=cv2.contourArea).reshape(-1, 2)
    if len(points) < 8 or nearest is None:
        return mask, 0.0
    dist, labels, table = nearest
    height, width = dist.shape
    px = np.clip(points[:, 0], 0, width - 1)
    py = np.clip(points[:, 1], 0, height - 1)
    hit = dist[py, px] <= float(band)
    support = float(hit.mean()) if hit.size else 0.0
    new_points = points.astype(np.float32).copy()
    if hit.any():
        lab = labels[py[hit], px[hit]]
        new_points[hit] = table[lab].astype(np.float32)
    if smooth and len(new_points) > smooth:
        k = int(smooth)
        kernel = np.ones(k, dtype=np.float32) / k
        for axis in (0, 1):
            padded = np.r_[new_points[-k:, axis], new_points[:, axis], new_points[:k, axis]]
            new_points[:, axis] = np.convolve(padded, kernel, mode="same")[k:-k]
    out = np.zeros_like(mask)
    cv2.fillPoly(out, [np.round(new_points).astype(np.int32)], 255)
    return out, support


def signature(frame: np.ndarray, polygon: Sequence[float], size: int = 32):
    """Отпечаток объекта: кроп по контуру, нормированный (для NCC).

    Считается по ПОДГОТОВЛЕННОМУ кадру (гамма + CLAHE + двусторонний): у ночного
    видео сырая яркость гуляет от фар и экспозиции, и один и тот же объект на
    соседних кадрах даёт разный отпечаток.
    """
    if frame is None or polygon is None or len(polygon) < 6:
        return None
    mask = mask_from_polygon(polygon, frame.shape[0], frame.shape[1])
    ys, xs = np.nonzero(mask)
    if xs.size < 16:
        return None
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    crop = frame[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    patch = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    pmask = cv2.resize(mask[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_NEAREST)
    values = (patch.astype(np.float32) * (pmask > 127)).ravel()
    values -= values.mean()
    norm = float(np.linalg.norm(values))
    return values / norm if norm > 1e-6 else None


def ncc(a, b) -> float:
    """Сходство двух отпечатков, −1…1."""
    if a is None or b is None or a.shape != b.shape:
        return -1.0
    return float(np.dot(a, b))


# ------------------------------------------------------------------- состояние
@dataclass
class _Run:
    """Один протягиваемый контур."""

    track_id: int
    base: Detection
    mask: np.ndarray
    polygon: List[float]
    area0: float
    area: float
    sig: Optional[np.ndarray]
    stop_frame: Optional[int]
    frames: List[int] = field(default_factory=list)
    strikes: int = 0
    drift: int = 0
    done: bool = False


def _make_det(base: Detection, polygon: List[float], frame: int,
              width: int, height: int) -> Detection:
    det = base.copy()
    det.FrameIndex = frame
    det.IsRestored = True
    det.IsEdgeContinuation = True
    det.IsOccluded = False
    det.IsWeak = False
    xs = [polygon[i] for i in range(0, len(polygon) - 1, 2)]
    ys = [polygon[i + 1] for i in range(0, len(polygon) - 1, 2)]
    x0 = int(max(0, min(width - 1, round(min(xs)))))
    y0 = int(max(0, min(height - 1, round(min(ys)))))
    x1 = int(max(x0 + 1, min(width, round(max(xs)))))
    y1 = int(max(y0 + 1, min(height, round(max(ys)))))
    det.X, det.Y, det.Width, det.Height = x0, y0, x1 - x0, y1 - y0
    det.MaskPolygon = list(polygon)
    det.FrameWidth, det.FrameHeight = width, height
    return det


def _polygon_of(det: Detection, frame_img: Optional[np.ndarray]) -> Optional[List[float]]:
    """Контур объекта: из маски сегментации, иначе — по кромкам внутри бокса."""
    if det.MaskPolygon and len(det.MaskPolygon) >= 6:
        return [float(v) for v in det.MaskPolygon]
    if frame_img is None:
        return None
    mask = cutout.refine_object_mask(frame_img, det, pad=2, grow=3).astype(np.uint8) * 255
    if int(mask.sum()) == 0:
        return None
    return polygon_from_mask(mask, 1.5)


def _make_dis(opts: ContourOptions):
    presets = {"ultrafast": cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST,
               "fast": cv2.DISOPTICAL_FLOW_PRESET_FAST,
               "medium": cv2.DISOPTICAL_FLOW_PRESET_MEDIUM}
    return cv2.DISOpticalFlow_create(
        presets.get(str(opts.flow_preset).lower(), cv2.DISOPTICAL_FLOW_PRESET_FAST))


def _step(run: _Run, frame: int, prepared, nearest, flow, backward: bool,
          opts: ContourOptions, report: BorderWalkReport,
          width: int, height: int) -> Optional[Detection]:
    """Один шаг протягивания: маска -> новый кадр.

    Возвращает детекцию для этого кадра или None (и тогда помечает прогон
    остановленным, с причиной в отчёте).
    """
    warped = warp_mask(run.mask, flow, backward=backward)
    snapped, support = snap_to_edges(warped, nearest, opts.snap_band, opts.snap_smooth)
    area = float(snapped.sum())
    if area < max(opts.min_area_share * run.area0, opts.min_side * opts.min_side):
        report.skipped[int(run.track_id)] = "объект ушёл из кадра"
        run.done = True
        return None
    if area > opts.max_grow * run.area0:
        report.skipped[int(run.track_id)] = "контур переехал на другой объект"
        run.done = True
        return None
    if run.area > 0 and area > opts.max_step_grow * run.area:
        report.skipped[int(run.track_id)] = "прыжок размера контура"
        run.done = True
        return None
    polygon = polygon_from_mask(snapped, opts.approx_eps)
    if polygon is None or len(polygon) < 2 * opts.min_points:
        report.skipped[int(run.track_id)] = "контур выродился"
        run.done = True
        return None

    sig = signature(prepared, polygon)
    if ncc(run.sig, sig) < opts.min_continuity:
        run.drift += 1
        if run.drift >= opts.strikes:
            report.skipped[int(run.track_id)] = "объект в контуре сменился"
            run.done = True
            return None
    else:
        run.drift = 0
    if support < opts.min_support:
        run.strikes += 1
        if run.strikes >= opts.strikes:
            report.skipped[int(run.track_id)] = "контур не лежит на кромках"
            run.done = True
            return None
    else:
        run.strikes = 0

    det = _make_det(run.base, polygon, frame, width, height)
    run.mask = snapped
    run.polygon = polygon
    run.area = area
    if sig is not None:
        run.sig = sig
    run.frames.append(frame)
    return det


def extend_contours(dets_by_frame: Dict[int, List[Detection]], tracks: List,
                    provider, frame_size: Tuple[int, int] = (0, 0),
                    options: Optional[ContourOptions] = None,
                    log=None) -> BorderWalkReport:
    """Протянуть контуры всех треков на соседние кадры.

    Сначала убираются все ранее достроенные кадры (бокс по треку, старые
    эвристики): контур строится заново от настоящих детекций модели и
    прекращается на первой же настоящей детекции.
    """
    opts = options or ContourOptions()
    report = BorderWalkReport()
    if not opts.enabled or provider is None:
        return report
    width, height = int(frame_size[0] or 0), int(frame_size[1] or 0)

    # 1. выкинуть всё, что было достроено раньше
    for frame in list(dets_by_frame):
        dets = dets_by_frame[frame]
        kept = [d for d in dets if not getattr(d, "IsRestored", False)]
        for d in dets:
            if getattr(d, "IsRestored", False) and d.TrackId is not None:
                report.removed.setdefault(int(d.TrackId), []).append(frame)
        if kept:
            dets_by_frame[frame] = kept
        else:
            dets_by_frame.pop(frame, None)

    get_frame = getattr(provider, "frame", provider)
    real: Dict[int, Dict[int, Detection]] = {}
    for frame in sorted(dets_by_frame):
        for d in dets_by_frame[frame]:
            if d.TrackId is not None and not getattr(d, "IsRestored", False):
                real.setdefault(int(d.TrackId), {})[frame] = d
    if not real:
        return report

    known = [f for frames in real.values() for f in frames]
    total = int(getattr(provider, "frame_count", 0) or 0) or (max(known) + 1)
    if not width or not height:
        probe = get_frame(min(known))
        if probe is None:
            return report
        height, width = probe.shape[:2]

    # опорная детекция трека (для класса/уверенности в RESULT)
    base_of: Dict[int, Detection] = {}
    frames_of: Dict[int, List[int]] = {}
    for tid, frames in real.items():
        ordered = sorted(frames)
        frames_of[tid] = ordered
        base = frames[ordered[0]]
        for f in ordered:
            if frames[f].MaskPolygon:
                base = frames[f]
                break
        base_of[tid] = base

    # кадр -> [(трек, детекция)]: по этому индексу волна заводит новые контуры
    by_frame: Dict[int, List[Tuple[int, Detection]]] = {}
    for tid, frames in real.items():
        for f, det in frames.items():
            by_frame.setdefault(f, []).append((tid, det))

    # 2. две волны: вперёд и назад
    for direction in (1, -1):
        _sweep(dets_by_frame, by_frame, frames_of, base_of, get_frame, direction,
               total, width, height, opts, report)

    for frame in [f for f, dets in dets_by_frame.items() if not dets]:
        dets_by_frame.pop(frame, None)
    if log is not None:
        log.info(report.summary())
    return report


def _covered(dets_by_frame: Dict[int, List[Detection]], frame: int, track_id: int) -> bool:
    """На кадре уже есть детекция этого трека (доисканная с другой стороны)."""
    for d in dets_by_frame.get(frame, ()):
        if d.TrackId is not None and int(d.TrackId) == int(track_id):
            return True
    return False


def _sweep(dets_by_frame: Dict[int, List[Detection]], by_frame, frames_of, base_of,
           get_frame, direction: int, total: int, width: int, height: int,
           opts: ContourOptions, report: BorderWalkReport) -> None:
    """Одна волна: кадры идут по порядку, все активные контуры — вместе."""
    order = range(0, total) if direction > 0 else range(total - 1, -1, -1)
    dis = _make_dis(opts)
    active: List[_Run] = []
    prev_prepared = None
    for frame in order:
        frame_img = get_frame(frame)
        if frame_img is None:
            continue
        prepared = cutout.prepare_for_canny(frame_img)

        # --- шаг всех активных контуров на этот кадр
        if active and prev_prepared is not None:
            edges = cutout.canny_edges(prepared, prepared=True)
            nearest = nearest_edge_maps(edges)
            if direction > 0:
                flow = dis.calc(prev_prepared, prepared, None)
                backward = False
            else:
                flow = dis.calc(prepared, prev_prepared, None)
                backward = True
            still: List[_Run] = []
            for run in active:
                if run.done or len(run.frames) >= opts.max_frames:
                    continue
                if run.stop_frame is not None:
                    if direction > 0 and frame >= run.stop_frame:
                        continue
                    if direction < 0 and frame <= run.stop_frame:
                        continue
                if _covered(dets_by_frame, frame, run.track_id):
                    run.done = True          # кадр уже занят этим же треком
                    continue
                det = _step(run, frame, prepared, nearest, flow, backward, opts,
                            report, width, height)
                if det is not None:
                    dets_by_frame.setdefault(frame, []).append(det)
                    bucket = report.filled if run.stop_frame is not None else report.added
                    bucket.setdefault(int(run.track_id), []).append(frame)
                if not run.done:
                    still.append(run)
            active = still

        # --- новые контуры с этого кадра (настоящая детекция = старт)
        for tid, det in by_frame.get(frame, ()):
            polygon = _polygon_of(det, frame_img)
            if polygon is None:
                continue
            det.MaskPolygon = [float(v) for v in polygon]
            ordered = frames_of[tid]
            index = ordered.index(frame)
            if direction > 0:
                stop = ordered[index + 1] if index + 1 < len(ordered) else None
            else:
                stop = ordered[index - 1] if index > 0 else None
            if stop is not None and abs(stop - frame) - 1 > opts.max_gap:
                stop = None
            mask = mask_from_polygon(polygon, height, width)
            area = float(mask.sum())
            if area <= 0:
                continue
            active.append(_Run(track_id=int(tid), base=base_of[tid], mask=mask,
                               polygon=polygon, area0=area, area=area,
                               sig=signature(prepared, polygon), stop_frame=stop))
        prev_prepared = prepared
