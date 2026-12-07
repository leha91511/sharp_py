"""Гигиена результатов поиска: двойники треков и кадры без контура.

Раньше этот модуль достраивал кадры по боксу (прогноз скорости + проверки
«кромка в полосе сильнее фона»). После перехода на Кэнни и оптический поток эту
работу делает `contourtrack` — он переносит настоящий контур объекта и не
нуждается ни в прогнозе бокса, ни в порогах по полосе.

Здесь осталось то, что к доискиванию отношения не имеет, но без чего результат
поиска выглядит грязно:

* `drop_duplicate_tracks` — один объект, заведённый двумя треками (короткая
  «тень» сидит на том же месте), даёт два контура на кадре;
* `drop_covered_frames` — доисканный кадр, на котором уже есть чужой контур
  (трек A кончился, трек B начался с того же объекта);
* `fill_restored_polygons` — доисканный кадр без силуэта: контур берём по
  рёбрам Кэнни, а если его нет — кадр снимаем (рамка ни на чём хуже пропуска).
"""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .models import Detection


@dataclass
class BorderWalkOptions:
    """Пороги гигиены результатов."""

    enabled: bool = True
    duplicate_iou: float = 0.50      # два трека на одном месте — это один объект
    duplicate_overlap: float = 0.60  # доля общих кадров с таким перекрытием
    # проверка ложных объектов («все попытки», снятые с полного кадра)
    check_frames: int = 6            # сколько кадров трека сверяем
    probe_conf: float = 0.02         # порог попытки: ниже него попыткой не считаем
    probe_iou: float = 0.30          # попытка должна попасть на бокс трека
    min_mean_conf: float = 0.05      # средняя по попыткам ниже — объекта нет
    workers: int = 4


@dataclass
class BorderWalkReport:
    """Что сделал проход — для лога и статистики поиска."""

    added: Dict[int, List[int]] = field(default_factory=dict)     # трек -> кадры
    filled: Dict[int, List[int]] = field(default_factory=dict)    # трек -> кадры в провалах
    center: Dict[int, List[int]] = field(default_factory=dict)    # трек -> кадры в середине
    duplicates: Dict[int, int] = field(default_factory=dict)      # двойник -> оставленный трек
    shapes: Dict[int, List[int]] = field(default_factory=dict)    # трек -> кадры с контуром
    covered: Dict[int, List[int]] = field(default_factory=dict)   # трек -> снятые дубли
    removed: Dict[int, List[int]] = field(default_factory=dict)   # трек -> кадры
    skipped: Dict[int, str] = field(default_factory=dict)         # трек -> почему нет
    phantoms: Dict[int, str] = field(default_factory=dict)         # ложный -> причина
    attempts: Dict[int, List[float]] = field(default_factory=dict) # трек -> попытки


    @property
    def added_total(self) -> int:
        return sum(len(v) for v in self.added.values())

    @property
    def center_total(self) -> int:
        return sum(len(v) for v in self.center.values())

    @property
    def filled_total(self) -> int:
        return sum(len(v) for v in self.filled.values())

    @property
    def removed_total(self) -> int:
        return sum(len(v) for v in self.removed.values())

    @property
    def shapes_total(self) -> int:
        return sum(len(v) for v in self.shapes.values())

    @property
    def covered_total(self) -> int:
        return sum(len(v) for v in self.covered.values())

    def summary(self) -> str:
        parts = [f"Контуры по кадрам: доискано {self.added_total} у {len(self.added)} объектов",
                 f"закрыто провалов {self.filled_total} у {len(self.filled)}"]
        if self.phantoms:
            parts.append(f"убрано ложных объектов {len(self.phantoms)}")
        if self.removed_total:
            parts.append(f"снято прежних достроек {self.removed_total}")
        if self.duplicates:
            parts.append(f"треков-двойников {len(self.duplicates)}")
        if self.covered_total:
            parts.append(f"кадров под чужим контуром {self.covered_total}")
        if self.shapes_total:
            parts.append(f"контуров по кромкам {self.shapes_total}")
        return "; ".join(parts)


class VideoFrameProvider:
    """Кадры по номеру из файла: один VideoCapture и кэш последних кадров."""

    def __init__(self, path: str, frame_count: Optional[int] = None):
        self.path = path
        self.cap = cv2.VideoCapture(path)
        self.frame_count = int(frame_count or 0)
        if not self.frame_count:
            try:
                self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            except Exception:                     # noqa: BLE001
                self.frame_count = 0
        self._cache: Dict[int, Optional[np.ndarray]] = {}

    def frame(self, index: int) -> Optional[np.ndarray]:
        index = int(index)
        if index < 0:
            return None
        if self.frame_count and index >= self.frame_count:
            return None
        if index in self._cache:
            return self._cache[index]
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = self.cap.read()
        if not ok:
            self._cache[index] = None
            return None
        if len(self._cache) > 48:
            self._cache.clear()
        self._cache[index] = frame
        return frame

    def clone(self) -> "VideoFrameProvider":
        """Второй такой же провайдер: VideoCapture не потокобезопасен."""
        return VideoFrameProvider(self.path, self.frame_count)

    def prefetch(self, indices) -> None:
        """Читает нужные кадры подряд (grab/retrieve), чтобы не искать каждый."""
        todo = sorted({int(i) for i in indices
                       if int(i) >= 0 and int(i) not in self._cache})
        if not todo:
            return
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, todo[0])
        current = todo[0]
        wanted = set(todo)
        while current <= todo[-1]:
            ok = self.cap.grab()
            if not ok:
                break
            if current in wanted:
                ok, frame = self.cap.retrieve()
                self._cache[current] = frame if ok else None
            current += 1

    def close(self) -> None:
        try:
            self.cap.release()
        except Exception:                          # noqa: BLE001
            pass

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()
        return False


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax, ay, aw, ah = a[0], a[1], a[2], a[3]
    bx, by, bw, bh = b[0], b[1], b[2], b[3]
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    union = aw * ah + bw * bh - inter
    return float(inter) / float(union) if union > 0 else 0.0


def drop_duplicate_tracks(dets_by_frame: Dict[int, List[Detection]],
                          tracks: List,
                          options: Optional[BorderWalkOptions] = None,
                          log=None) -> BorderWalkReport:
    """Убрать треки-двойники: два трека на одном объекте дают два контура.

    Слабый трек (у него вдвое меньше настоящих детекций) удаляется целиком: и
    детекции, и строка в RESULT — один объект остаётся одной строкой.
    """
    opts = options or BorderWalkOptions()
    report = BorderWalkReport()
    boxes: Dict[int, Dict[int, Tuple[float, float, float, float]]] = {}
    own: Dict[int, Dict[int, Tuple[float, float, float, float]]] = {}
    real: Dict[int, int] = {}
    for frame, dets in dets_by_frame.items():
        for d in dets:
            if d.TrackId is None:
                continue
            tid = int(d.TrackId)
            boxes.setdefault(tid, {})[frame] = (d.X, d.Y, d.Width, d.Height)
            if not getattr(d, "IsRestored", False):
                real[tid] = real.get(tid, 0) + 1
                # свои (настоящие) кадры: двойника опознаём только по ним, иначе
                # доисканный «хвост» может случайно лечь на чужую машину
                own.setdefault(tid, {})[frame] = (d.X, d.Y, d.Width, d.Height)
    if len(boxes) < 2:
        return report

    order = sorted(boxes, key=lambda t: (-real.get(t, 0), -len(boxes[t])))
    kept: List[int] = []
    removed: Dict[int, int] = {}
    for tid in order:
        mine = own.get(tid) or {}
        if not mine:
            continue
        twin = None
        for strong in kept:
            if real.get(tid, 0) * 2 > real.get(strong, 0):
                continue                      # трек не слабее — это не «тень»
            # сравниваем только НАСТОЯЩИЕ кадры обоих треков: доисканный «хвост»
            # впереди идущей машины ложится туда, где едет следующая, и она
            # ошибочно признавалась двойником
            theirs = own.get(strong) or {}
            common = [f for f in mine if f in theirs]
            if len(common) < max(3, opts.duplicate_overlap * len(mine)):
                continue
            same = sum(1 for f in common
                       if _iou(mine[f], theirs[f]) >= opts.duplicate_iou)
            if same >= opts.duplicate_overlap * len(common):
                twin = strong
                break
        if twin is None:
            kept.append(tid)
        else:
            removed[tid] = twin

    if not removed:
        return report
    for frame in list(dets_by_frame):
        dets_by_frame[frame] = [d for d in dets_by_frame[frame]
                                if d.TrackId is None or int(d.TrackId) not in removed]
        if not dets_by_frame[frame]:
            dets_by_frame.pop(frame, None)
    tracks[:] = [t for t in tracks if int(t.id) not in removed]
    report.duplicates = removed
    if log is not None:
        log.info(f"Треки-двойники: убрано {len(removed)} "
                 f"(#{', #'.join(str(t) for t in sorted(removed))})")
    return report


def drop_covered_frames(dets_by_frame: Dict[int, List[Detection]],
                        options: Optional[BorderWalkOptions] = None,
                        log=None) -> BorderWalkReport:
    """Снять доисканный кадр, если на этом же месте уже есть чужой контур."""
    opts = options or BorderWalkOptions()
    report = BorderWalkReport()
    real: Dict[int, int] = {}
    for dets in dets_by_frame.values():
        for d in dets:
            if not getattr(d, "IsRestored", False) and d.TrackId is not None:
                real[int(d.TrackId)] = real.get(int(d.TrackId), 0) + 1

    def rank(d) -> Tuple[int, int]:
        return (0 if getattr(d, "IsRestored", False) else 1,
                real.get(int(d.TrackId or -1), 0))

    for frame in sorted(dets_by_frame):
        dets = dets_by_frame[frame]
        drop = []
        for d in dets:
            if not getattr(d, "IsRestored", False):
                continue
            mine = (d.X, d.Y, d.Width, d.Height)
            for other in dets:
                if other is d or other.TrackId == d.TrackId:
                    continue
                if _iou(mine, (other.X, other.Y, other.Width, other.Height)) < opts.duplicate_iou:
                    continue
                if rank(other) > rank(d):
                    drop.append(d)
                    break
        if not drop:
            continue
        for d in drop:
            report.removed.setdefault(int(d.TrackId or -1), []).append(frame)
            dets.remove(d)
        if not dets:
            dets_by_frame.pop(frame, None)
    if log is not None and report.removed:
        log.info(f"Снято доисканных дублей на чужих кадрах: {report.removed_total} "
                 f"у {len(report.removed)} треков")
    return report


# ------------------------------------------------- контуры доисканных кадров
def _local_polygon(img: np.ndarray, det: Detection, pad: int, grow: int,
                   width: int, height: int):
    """Силуэт объекта по рёбрам Кэнни внутри бокса детекции."""
    from . import cutout as _cutout

    mask = _cutout.refine_object_mask(img, det, pad=pad, grow=grow)
    x0 = max(0, int(det.X))
    y0 = max(0, int(det.Y))
    x1 = min(width, x0 + max(1, int(det.Width)))
    y1 = min(height, y0 + max(1, int(det.Height)))
    area = float((x1 - x0) * (y1 - y0))
    if mask is None or area <= 0 or mask.sum() <= 0:
        return None, None
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None
    big = cv2.approxPolyDP(max(contours, key=cv2.contourArea), 2.5, True)
    if len(big) < 3:
        return None, None
    poly: List[float] = []
    for point in big.reshape(-1, 2):
        poly.append(float(min(width - 1, max(0, point[0]))))
        poly.append(float(min(height - 1, max(0, point[1]))))
    return poly, cv2.contourArea(big) / area


def _shift_polygon(poly: Sequence[float], from_box: Sequence[float],
                   to_box: Sequence[float], width: int, height: int) -> List[float]:
    """Перенести силуэт с одного кадра трека на другой (масштаб по боксам)."""
    fx, fy, fw, fh = [float(v) for v in from_box[:4]]
    tx, ty, tw, th = [float(v) for v in to_box[:4]]
    sx = tw / fw if fw > 0 else 1.0
    sy = th / fh if fh > 0 else 1.0
    out: List[float] = []
    for i in range(0, len(poly) - 1, 2):
        px = tx + (float(poly[i]) - fx) * sx
        py = ty + (float(poly[i + 1]) - fy) * sy
        out.append(float(min(width - 1, max(0, px))))
        out.append(float(min(height - 1, max(0, py))))
    return out


def _polygon_area(poly: Sequence[float]) -> float:
    pts = [(float(poly[i]), float(poly[i + 1])) for i in range(0, len(poly) - 1, 2)]
    if len(pts) < 3:
        return 0.0
    acc = 0.0
    for i in range(len(pts)):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % len(pts)]
        acc += x1 * y2 - x2 * y1
    return abs(acc) * 0.5


def fill_restored_polygons(dets_by_frame: Dict[int, List[Detection]],
                           provider,
                           frame_size: Tuple[int, int] = (0, 0),
                           options: Optional[BorderWalkOptions] = None,
                           log=None, pad: int = 2, grow: int = 3,
                           min_points: int = 4,
                           filled_share: float = 0.85,
                           small_side: int = 40,
                           min_area_share: float = 0.25) -> BorderWalkReport:
    """Настоящий контур для доисканных кадров, а не прямоугольник бокса.

    Основной движок (`contourtrack`) приносит контур сам. Эта проверка нужна для
    кадров, доисканных другими путями (сборщик треков), и как страховка: если
    контура по рёбрам нет и перенести нечего — кадр снимается.
    """
    opts = options or BorderWalkOptions()
    report = BorderWalkReport()
    width, height = int(frame_size[0] or 0), int(frame_size[1] or 0)
    frame_of = getattr(provider, "frame", provider)

    local: Dict[Tuple[int, int], Tuple[List[float], float]] = {}
    for frame in sorted(dets_by_frame):
        restored = [d for d in dets_by_frame[frame]
                    if getattr(d, "IsRestored", False)]
        if not restored:
            continue
        img = frame_of(frame)
        if img is None:
            continue
        if not width or not height:
            height, width = img.shape[:2]
        for d in restored:
            poly, share = _local_polygon(img, d, pad, grow, width, height)
            if poly is not None and len(poly) >= 2 * min_points:
                local[(int(d.TrackId or -1), frame)] = (poly, share)

    refs: Dict[int, Dict[int, Tuple[List[float], Tuple[float, float, float, float]]]] = {}
    for frame in sorted(dets_by_frame):
        for d in dets_by_frame[frame]:
            tid = int(d.TrackId or -1)
            if tid < 0:
                continue
            box = (d.X, d.Y, d.Width, d.Height)
            if not getattr(d, "IsRestored", False):
                if d.MaskPolygon:
                    refs.setdefault(tid, {})[frame] = (list(d.MaskPolygon), box)
                continue
            got = local.get((tid, frame))
            if got is not None and got[1] < filled_share:
                refs.setdefault(tid, {})[frame] = (got[0], box)

    for frame in sorted(dets_by_frame):
        dets = dets_by_frame[frame]
        drop = []
        for d in [x for x in dets if getattr(x, "IsRestored", False)]:
            tid = int(d.TrackId or -1)
            box = (d.X, d.Y, d.Width, d.Height)
            got = local.get((tid, frame))
            poly, share = got if got is not None else (None, None)
            good = poly is not None and share is not None and share < filled_share
            if not good and poly is not None and min(box[2], box[3]) <= small_side:
                good = True          # тонкая полоска у края: её силуэт и есть полоска
            if not good:
                own = refs.get(tid) or {}
                near = None
                for rf in own:
                    if rf == frame:
                        continue
                    if near is None or abs(rf - frame) < abs(near - frame):
                        near = rf
                if near is not None:
                    ref_poly, ref_box = own[near]
                    moved = _shift_polygon(ref_poly, ref_box, box, width, height)
                    if _polygon_area(moved) >= min_area_share * max(1.0, box[2] * box[3]):
                        poly, good = moved, True
            if not good:
                drop.append(d)
                continue
            d.MaskPolygon = poly
            report.shapes.setdefault(tid, []).append(frame)
        if drop:
            for d in drop:
                report.removed.setdefault(int(d.TrackId or -1), []).append(frame)
                if d in dets:
                    dets.remove(d)
            if not dets:
                dets_by_frame.pop(frame, None)
    if log is not None and (report.shapes or report.removed):
        log.info(f"Контуры доисканных кадров: {report.shapes_total} нарисовано, "
                 f"{report.removed_total} снято без контура")
    return report


# ---------------------------------------------------- ложные объекты («фантомы»)
# декодер ffmpeg не переживает параллельное чтение одного файла из потоков:
# кадры читаем под общим замком, сеть считаем параллельно (она и медленная)
_READ_LOCK = threading.Lock()
def _iou(a, b) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


def _probe_track(track_id, items, provider, detector, options):  # items: (кадр, детекция)
    """«Все попытки» для одного трека: уверенность на полном кадре по кадрам.

    Попытка = лучшая детекция полного кадра, попавшая на бокс трека; если такого
    нет — попытка равна нулю (объекта на полном кадре не видно). Средняя по
    попыткам и есть «насколько уверенно объект вообще существует»: у настоящего
    объекта она высокая почти в каждом кадре, у разметки — одно случайное
    уверенное попадание и нули в остальных.
    """
    frames = sorted({int(f) for f, _d in items})
    if not frames:
        return track_id, [], [], []
    n = min(options.check_frames, len(frames))
    picks = [frames[int(round((len(frames) - 1) * i / max(1, n - 1)))]
             for i in range(n)]
    attempts: List[float] = []
    textures: List[float] = []
    for index in picks:
        det = min(items, key=lambda pair: abs(pair[0] - index))[1]
        with _READ_LOCK:
            frame = provider.frame(index)
        if frame is None:
            continue
        best = 0.0
        for got in detector.detect(frame, options.probe_conf, 0.45):
            if _iou((got.X, got.Y, got.Width, got.Height),
                    (det.X, det.Y, det.Width, det.Height)) >= options.probe_iou:
                best = max(best, float(got.Confidence))
        attempts.append(best)
    return track_id, attempts, [], []


def drop_false_tracks(dets_by_frame: Dict[int, List[Detection]], tracks,
                      provider, detector, frame_size: Tuple[int, int] = (0, 0),
                      options: Optional[BorderWalkOptions] = None,
                      log=None) -> BorderWalkReport:
    """Убрать ложные объекты: то, что модель нашла в разметке, луже или блике.

    Решение принимается **не по классу** (в ролике может быть настоящий самолёт
    или лодка), а по тому, насколько объект вообще существует для модели: с
    полного кадра снимаются все попытки, включая «не нашлось вовсе» (0), и
    считается средняя. Ложное пятно даёт одну случайную уверенную попытку и нули
    в остальных кадрах; настоящий объект уверенно находится почти в каждом.

    Убираем трек, только если средняя практически ноль (`min_mean_conf`):
    такого объекта на полном кадре нет ни в одном кадре его жизни. Всё, что
    выше, остаётся — слабые, но настоящие объекты (тёмная машина вдали) тоже
    дают низкую среднюю, и резать их нельзя.
    """
    opts = options or BorderWalkOptions()
    report = BorderWalkReport()
    if not opts.enabled or provider is None or detector is None:
        return report
    index: Dict[int, List[Detection]] = {}
    for frame, dets in dets_by_frame.items():
        for det in dets:
            if det.TrackId is None or getattr(det, "IsRestored", False):
                continue
            # номер кадра берём из словаря: у детекций из файла скана
            # `FrameIndex` не заполнен, и проверка «съедала» все треки подряд
            index.setdefault(int(det.TrackId), []).append((int(frame), det))
    if not index:
        return report

    jobs = sorted(index.items())
    results = []
    workers = max(1, int(opts.workers))
    if workers == 1 or len(jobs) < 3:
        for tid, items in jobs:
            results.append(_probe_track(tid, items, provider, detector, opts))
    else:
        from concurrent.futures import ThreadPoolExecutor
        providers = [provider.clone() for _ in range(min(workers, len(jobs)))]

        def run(pair):
            slot, (tid, items) = pair
            return _probe_track(tid, items, providers[slot % len(providers)],
                                detector, opts)

        try:
            with ThreadPoolExecutor(max_workers=len(providers)) as pool:
                results = list(pool.map(run, list(enumerate(jobs))))
        finally:
            for clone in providers:
                try:
                    clone.close()
                except Exception:                 # noqa: BLE001
                    pass

    drop: Dict[int, str] = {}
    for tid, attempts, textures, _ in results:
        if not attempts:
            continue
        report.attempts[tid] = [round(v, 2) for v in attempts]
        mean = sum(attempts) / float(len(attempts))
        if mean < opts.min_mean_conf:
            drop[tid] = (f"полный кадр не видит объект: средняя {mean:.2f} "
                         f"по {len(attempts)} попыткам")
    for tid, reason in drop.items():
        report.phantoms[tid] = reason
        frames = sorted({f for f, _d in index.get(tid, [])})
        for frame, dets in dets_by_frame.items():
            dets[:] = [d for d in dets if d.TrackId is None or int(d.TrackId) != tid]
        report.removed[tid] = frames
    if report.phantoms:
        keep = [t for t in tracks if int(getattr(t, "id", -1)) not in report.phantoms]
        tracks[:] = keep
    if log is not None and report.phantoms:
        for tid in sorted(report.phantoms):
            log.info(f"Ложный объект {tid}: {report.phantoms[tid]}")
    return report
