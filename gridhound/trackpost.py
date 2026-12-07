"""Сборка треков по результатам поиска — постобработка, а не инференс.

Зачем это вообще нужно. Предварительный поиск выдаёт «плоские» детекции по кадрам.
Из них в RESULT попадали номера треков, но сами треки собирались «как получится»:

* класс объекта решал каждый кадр отдельно — поэтому на одной машине появлялись
  `car`, потом `truck`, потом `bus` (на ночном ролике это 56 дублей на один объект);
* размер объекта мог скачком вырасти вдвое — когда рядом стоящая машина
  «слипалась» с ним в один бокс (и именно этот бокс потом получал класс `truck`);
* объект, который перестал детектироваться (обрезан краем кадра, частично закрыт),
  пропадал из списка, хотя он физически есть.

Что делает этот модуль (один проход по уже посчитанным кадрам):

1. **Собирает треки** с предсказанием положения по истории движения (линейная
   экстраполяция по последним наблюдениям).
2. **Голосует за класс по всему треку** — взвешенно по уверенности и качеству
   наблюдения. Класс объекта перестаёт зависеть от одного кадра.
3. **Держит медиану размера**: рост/усадка больше `median_max_dev` за кадр не
   принимается как наблюдение (объект не может «вырасти» на 40% без причины —
   это признак слияния или чужого бокса). Если новый размер держится несколько
   кадров подряд, медиана пересчитывается: машина реально подъехала к камере.
4. **Не даёт боксу поглотить два трека** (защита от слияния): если бокс подходит
   двум трекам, а объединение их предсказаний совпадает с этим боксом, бокс не
   становится наблюдением ни для одного из них — оба продолжают жить по своей
   истории. На реальном ролике IoU(объединение предсказаний, слипшийся бокс) = 0.89.
5. **Продолжает путь «по треку»**: подтверждённый трек (>= `confirm_hits` детекций)
   живёт без детекций до `max_coast` кадров; кадры помечаются как восстановленные,
   а если объект целиком лежит внутри бокса другого ДОСТОВЕРНОГО трека — как
   «перекрыт» (тогда не рисуется, но из RESULT не исчезает). Короткая «тень» из
   двух-трёх боксов не имеет права стереть с экрана уверенно отслеживаемый объект.
6. **Выбрасывает мусор**: трек, который встретился меньше `min_track_frames` кадров
   (одиночные случайные попадания вроде «лодки» на разметке), и короткие треки-дубли,
   которые больше половины своей жизни сидят на месте уже найденного объекта.

Никакого инференса: вход — уже посчитанные кадры, выход — те же кадры, но с
осмысленными номерами треков, одним классом на объект и заполненным путём.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .models import Detection
from .selection import SelectionLogic


# --------------------------------------------------------------------- настройки
@dataclass
class TrackOptions:
    """Пороги сборки треков. Значения подобраны по замерам на реальных роликах."""

    confirm_hits: int = 15          # столько детекций делают трек «устойчивым»
    min_track_frames: int = 2       # объект в одном кадре — случайное вхождение
    median_window: int = 15         # по скольким последним наблюдениям считаем медиану
    min_median_hits: int = 3        # пока наблюдений мало, медиана не считается
    median_max_dev: float = 0.30    # рост/усадка больше 30% за кадр — подозрительно
    grow_confirm: int = 3           # столько кадров подряд «новый размер» — это правда
    grow_tolerance: float = 0.15    # «тот же новый размер» — расхождение не больше 15%
    max_coast: int = 24             # кадров «по треку» без единой детекции
    gate_iou: float = 0.25          # привязка детекции к предсказанию трека
    gate_iou_edge: float = 0.12     # ...у объекта, который касается края кадра (мягче)
    size_gate: float = 1.50         # совсем нелепый бокс (в 2.5 раза больше медианы)
    conflict_iou: float = 0.20      # бокс подходит двум трекам сразу (мягко: решает union)
    track_overlap_iou: float = 0.30  # ...а сами треки друг с другом почти не пересекаются
    merge_union_iou: float = 0.72   # бокс == объединение двух предсказаний
                                    # (на реальном ролике 0.79–0.90: слипшийся бокс
                                    # бывает и чуть меньше объединения, и чуть больше)
    merge_dominant_iou: float = 0.60  # насколько бокс ближе к одному из треков
    occluded_cover: float = 0.60    # доля предсказания внутри чужой детекции
    min_inside: float = 0.35        # минимум предсказания внутри кадра, иначе ушёл
    weak_weight: float = 0.5        # вес слабой детекции в голосовании
    duplicate_iou: float = 0.50     # короткий трек «сидит» на том же месте
    duplicate_share: float = 0.50   # ...и так больше половины своей жизни


# ------------------------------------------------------------------ информация
@dataclass
class TrackInfo:
    """Итог по одному объекту ролика — то, что нужно RESULT и логу."""

    id: int
    class_name: str = ""
    confidence: float = 0.0
    votes: Dict[str, float] = field(default_factory=dict)
    median_w: float = 0.0
    median_h: float = 0.0
    first_frame: int = -1
    last_frame: int = -1
    frames_detected: int = 0
    frames_restored: int = 0
    frames_occluded: int = 0
    frames_edge: int = 0        # кадры, доисканные по рёбрам Кэнни (вход/выход)
    merges: int = 0
    size_rejects: int = 0
    best: Optional[Detection] = None

    @property
    def frames_present(self) -> int:
        return self.frames_detected + self.frames_restored


@dataclass
class TrackBuild:
    dets_by_frame: Dict[int, List[Detection]]
    tracks: List[TrackInfo]
    dropped: int = 0
    duplicates: int = 0


# --------------------------------------------------------------------- утилиты
def _iou(a, b) -> float:
    return SelectionLogic.iou(int(a[0]), int(a[1]), int(a[2]), int(a[3]),
                              int(b[0]), int(b[1]), int(b[2]), int(b[3]))


def _union(a, b) -> Tuple[int, int, int, int]:
    x0, y0 = min(a[0], b[0]), min(a[1], b[1])
    x1 = max(a[0] + a[2], b[0] + b[2])
    y1 = max(a[1] + a[3], b[1] + b[3])
    return x0, y0, x1 - x0, y1 - y0


def _box(d) -> Tuple[int, int, int, int]:
    return int(d.X), int(d.Y), int(d.Width), int(d.Height)


def _median(values: List[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    return float(ordered[mid]) if len(ordered) % 2 else \
        float(ordered[mid - 1] + ordered[mid]) / 2.0


def _touch_edge(box, frame_w: int, frame_h: int) -> bool:
    x, y, w, h = box
    if frame_w <= 0 or frame_h <= 0:
        return False
    return x <= 1 or y <= 1 or x + w >= frame_w - 1 or y + h >= frame_h - 1


def _inside_fraction(box, frame_w: int, frame_h: int) -> float:
    if frame_w <= 0 or frame_h <= 0:
        return 1.0
    x, y, w, h = box
    ix = max(0, min(x + w, frame_w) - max(x, 0))
    iy = max(0, min(y + h, frame_h) - max(y, 0))
    return (ix * iy) / float(max(1, w * h))


class _Box:
    """Бокс в виде, который понимает `_covered_fraction` (X/Y/Width/Height)."""

    __slots__ = ("X", "Y", "Width", "Height")

    def __init__(self, box):
        self.X, self.Y, self.Width, self.Height = int(box[0]), int(box[1]), int(box[2]), int(box[3])


def _covered_fraction(box, others) -> float:
    """Какая доля бокса накрыта другими боксами (для «объект перекрыт»)."""
    x, y, w, h = box
    if w <= 0 or h <= 0:
        return 0.0
    best = 0.0
    for other in others:
        ox, oy, ow, oh = _box(other)
        ix = max(0, min(x + w, ox + ow) - max(x, ox))
        iy = max(0, min(y + h, oy + oh) - max(y, oy))
        best = max(best, (ix * iy) / float(max(1, w * h)))
    return best


# ----------------------------------------------------------------------- трек
class _Track:
    """Живой трек во время прохода: история наблюдений, медиана размера, голоса."""

    __slots__ = ("id", "obs", "sizes", "votes", "hits", "frames_detected",
                 "frames_restored", "frames_occluded", "missed", "last_box",
                 "class_name", "best", "first_frame", "last_frame", "closed",
                 "pending_size", "merges", "size_rejects", "last_det", "opts")

    def __init__(self, track_id: int, frame: int, det: Detection,
                 opts: Optional[TrackOptions] = None):
        self.id = track_id
        self.obs: List[Tuple[int, Tuple[int, int, int, int]]] = []   # (кадр, бокс)
        self.opts = opts or TrackOptions()
        self.sizes: deque = deque(maxlen=self.opts.median_window)
        self.votes: Dict[str, float] = {}
        self.hits = 0
        self.frames_detected = 0
        self.frames_restored = 0
        self.frames_occluded = 0
        self.missed = 0
        self.pending_size: List[Tuple[int, int]] = []
        self.merges = 0
        self.size_rejects = 0
        self.closed = False
        self.first_frame = frame
        self.last_frame = frame
        self.class_name = det.ClassName
        self.last_box = _box(det)
        self.last_det = det
        best = det.copy()
        best.MaskPolygon = list(det.MaskPolygon) if det.MaskPolygon else None
        self.best = best

    # ---------------------------------------------------------------- медиана
    def median_size(self) -> Optional[Tuple[float, float]]:
        if len(self.sizes) < TrackOptions.min_median_hits:
            return None
        widths = [s[0] for s in self.sizes]
        heights = [s[1] for s in self.sizes]
        return _median(widths), _median(heights)

    # ------------------------------------------------------------- предсказание
    def predict(self, frame: int) -> Tuple[int, int, int, int]:
        """Линейная экстраполяция по последним наблюдениям (в кадрах)."""
        recent = self.obs[-5:]
        if len(recent) < 2:
            return self.last_box
        frames = [float(o[0]) for o in recent]
        weights = [1.0 + i * 0.5 for i in range(len(recent))]   # свежие важнее
        total = sum(weights)
        mf = sum(f * w for f, w in zip(frames, weights)) / total
        boxes = [o[1] for o in recent]
        predicted = []
        for idx in range(4):                       # x, y, w, h
            values = [float(b[idx]) for b in boxes]
            mv = sum(v * w for v, w in zip(values, weights)) / total
            var = sum(w * (f - mf) ** 2 for f, w in zip(frames, weights))
            if var <= 1e-6:
                predicted.append(mv)
                continue
            cov = sum(w * (f - mf) * (v - mv) for f, v, w in zip(frames, values, weights))
            slope = cov / var
            predicted.append(mv + slope * (frame - mf))
        x, y, w, h = predicted
        x, y, w, h = int(round(x)), int(round(y)), int(round(w)), int(round(h))
        w, h = max(4, w), max(4, h)
        median = self.median_size()
        if median is not None:
            # размер «не разъезжается»: экстраполяция не имеет права уводить его
            # дальше допуска от медианы (это и есть защита от внезапного роста)
            mw, mh = median
            w = int(max(mw * 0.7, min(mw * 1.3, w)))
            h = int(max(mh * 0.7, min(mh * 1.3, h)))
        return x, y, w, h

    # -------------------------------------------------------------- наблюдение
    def accept(self, frame: int, det: Detection, opts: TrackOptions) -> None:
        box = _box(det)
        det.TrackId = self.id
        self.obs.append((frame, box))
        if len(self.obs) > 40:
            del self.obs[0]
        self.sizes.append((det.Width, det.Height))
        # вес голоса — квадрат уверенности: уверенное наблюдение важнее пачки
        # «пограничных» мнений (car 0.85 против truck 0.46 на одном объекте)
        weight = float(det.Confidence) ** 2 * (opts.weak_weight if det.IsWeak else 1.0)
        self.votes[det.ClassName] = self.votes.get(det.ClassName, 0.0) + weight
        self.hits += 1
        self.frames_detected += 1
        self.missed = 0
        self.last_frame = frame
        self.last_box = box
        self.last_det = det
        if det.Confidence > self.best.Confidence:
            best = det.copy()
            best.MaskPolygon = list(det.MaskPolygon) if det.MaskPolygon else None
            self.best = best

    def coast(self, frame: int) -> None:
        self.missed += 1
        self.last_frame = frame

    def voted_class(self) -> Tuple[str, float, Dict[str, float]]:
        if not self.votes:
            return self.class_name, 0.0, {}
        total = sum(self.votes.values())
        name, weight = max(self.votes.items(), key=lambda kv: kv[1])
        return name, (weight / total if total > 0 else 0.0), dict(self.votes)

    def touch_edge(self, frame_w: int, frame_h: int) -> bool:
        return _touch_edge(self.last_box, frame_w, frame_h)


# ------------------------------------------------------------- основной проход
def build_tracks(dets_by_frame: Dict[int, List[Detection]],
                 opts: Optional[TrackOptions] = None,
                 frame_size: Tuple[int, int] = (0, 0)) -> TrackBuild:
    """Собрать треки из результатов поиска.

    `frame_size` — (ширина, высота) кадра; нужен для правил «касается края» и
    «объект ушёл из кадра». Если не задан, берётся из FrameWidth/FrameHeight детекций.
    """
    opts = opts or TrackOptions()
    frames = sorted(dets_by_frame)
    if not frames:
        return TrackBuild({}, [], 0)

    frame_w, frame_h = frame_size
    if not frame_w or not frame_h:
        for dets in dets_by_frame.values():
            for d in dets:
                if getattr(d, "FrameWidth", 0) and getattr(d, "FrameHeight", 0):
                    frame_w, frame_h = int(d.FrameWidth), int(d.FrameHeight)
                    break
            if frame_w:
                break

    active: List[_Track] = []
    finished: List[_Track] = []
    out: Dict[int, List[Detection]] = {}
    next_id = 1
    merged_total = 0

    for frame in frames:
        # бокс, который уже почти целиком за краем кадра, наблюдением быть не может:
        # иначе объект «живёт» за кадром и его не вырезать
        dets = [d for d in dets_by_frame[frame]
                if _inside_fraction(_box(d), frame_w, frame_h) >= 0.2]
        predictions = {t.id: t.predict(frame) for t in active}
        pre_existing = {t.id for t in active}      # треки, жившие до этого кадра

        # ---------- 1. слияния: один бокс === объединение двух предсказаний ----------
        merged_dets = set()
        pair_hits = []
        for det in dets:
            if det.IsWeak:
                continue
            box = _box(det)
            close = [t for t in active
                     if _iou(predictions[t.id], box) >= opts.conflict_iou]
            for i in range(len(close)):
                for j in range(i + 1, len(close)):
                    t1, t2 = close[i], close[j]
                    if _iou(predictions[t1.id], predictions[t2.id]) >= opts.track_overlap_iou:
                        continue          # треки и так почти совпадают — это дубль, не слияние
                    if _iou(_union(predictions[t1.id], predictions[t2.id]), box) < opts.merge_union_iou:
                        continue
                    iou1 = _iou(predictions[t1.id], box)
                    iou2 = _iou(predictions[t2.id], box)
                    pair_hits.append((t1, t2, det, iou1, iou2))
                    merged_dets.add(id(det))
        # «жадный» бокс не отдаём никому: оба трека продолжают по своей истории
        for t1, t2, det, iou1, iou2 in pair_hits:
            t1.merges += 1
            t2.merges += 1
            merged_total += 1

        # ---------- 2. привязка обычных детекций ----------
        candidates = []
        for det in dets:
            if id(det) in merged_dets:
                continue
            box = _box(det)
            for track in active:
                if track.closed:
                    continue
                pred = predictions[track.id]
                edge = track.touch_edge(frame_w, frame_h)
                iou = _iou(pred, box)
                if iou < (opts.gate_iou_edge if edge else opts.gate_iou):
                    continue
                if det.IsWeak and track.hits < opts.confirm_hits:
                    continue          # слабые детекции только продлевают устойчивый трек
                median = track.median_size()
                if median is not None:
                    # совсем нелепые боксы (в 2.5 раза больше медианы) даже не рассматриваем
                    mw, mh = median
                    if (abs(det.Width - mw) / max(1.0, mw) > opts.size_gate or
                            abs(det.Height - mh) / max(1.0, mh) > opts.size_gate):
                        continue
                candidates.append((iou, track, det, median is None, median))
        candidates.sort(key=lambda c: -c[0])

        assigned_tracks = set()      # трек уже занят в этом кадре (детекцию не отдаём)
        observed_tracks = set()      # ...и занят настоящим наблюдением
        assigned_dets = set()
        used_dets: List[Detection] = []
        for iou, track, det, _, median in candidates:
            if track.id in assigned_tracks or id(det) in assigned_dets:
                continue
            # ---------- медиана размера: не даём объекту «вырасти» скачком ----------
            if median is not None:
                pred = track.predict(frame)
                # опорный размер — больший из медианы и предсказания: плавный рост
                # (машина подъезжает) проходит, а скачок вбок/вдвое — нет
                ref_w = max(median[0], float(pred[2]))
                ref_h = max(median[1], float(pred[3]))
                dev_w = abs(det.Width - ref_w) / max(1.0, ref_w)
                dev_h = abs(det.Height - ref_h) / max(1.0, ref_h)
                if max(dev_w, dev_h) > opts.median_max_dev:
                    track.size_rejects += 1
                    track.pending_size.append((det.Width, det.Height))
                    track.pending_size = track.pending_size[-opts.grow_confirm:]
                    if not _size_change_confirmed(track, opts):
                        assigned_tracks.add(track.id)   # это кадр «по треку»
                        continue
                    # размер новый, но устойчивый (объект реально подъехал) — принимаем
                    track.sizes.clear()
                    track.sizes.append((det.Width, det.Height))
                    track.pending_size.clear()
            track.accept(frame, det, opts)
            assigned_tracks.add(track.id)
            observed_tracks.add(track.id)
            assigned_dets.add(id(det))
            used_dets.append(det)

        # ---------- 3. новые треки из неиспользованных сильных детекций ----------
        for det in dets:
            if det.IsWeak or id(det) in merged_dets or id(det) in assigned_dets:
                continue
            track = _Track(next_id, frame, det, opts)
            next_id += 1
            track.accept(frame, det, opts)
            active.append(track)
            assigned_tracks.add(track.id)
            observed_tracks.add(track.id)
            used_dets.append(det)

        # ---------- 4. треки без наблюдения: «по треку» или «перекрыт» ----------
        # «Перекрыт» — если предсказание целиком лежит в боксе ДРУГОГО объекта,
        # который в этом кадре есть (детекция или восстановленный бокс). Новые
        # одно-двухкадровые треки в роли перекрывателей не участвуют: это не
        # доказанный объект, а мусорный бокс (в том числе слипшийся).
        boxes_other: Dict[int, Tuple[int, int, int, int]] = {}
        hits_of: Dict[int, int] = {}
        for track in active:
            if track.id not in pre_existing:
                continue                      # заведён только что — не перекрыватель
            hits_of[track.id] = track.hits
            if track.id in observed_tracks:
                boxes_other[track.id] = _box(track.last_det)
            elif not track.closed:
                boxes_other[track.id] = track.predict(frame)
        frame_out: List[Detection] = list(used_dets)
        for track in list(active):
            if track.id in observed_tracks:
                continue
            # трек, у которого детекция была отброшена медианой размера, тоже
            # продолжается «по треку» — иначе объект мигнёт с экрана
            track.coast(frame)
            if track.missed > opts.max_coast:
                track.closed = True
                continue
            if track.hits < opts.confirm_hits:
                continue                      # неустойчивый трек не додумываем
            pred = track.predict(frame)
            if _inside_fraction(pred, frame_w, frame_h) < opts.min_inside:
                track.closed = True           # объект ушёл за край кадра
                continue
            # прятать объект может только достоверный трек: короткая «тень»
            # (пара случайных боксов) не имеет права стереть с экрана объект,
            # который уверенно отслеживается десятки кадров
            occluders = [_Box(b) for tid, b in boxes_other.items()
                         if tid != track.id
                         and hits_of.get(tid, 0) >= opts.confirm_hits
                         and hits_of.get(tid, 0) >= track.hits]
            covered = _covered_fraction(pred, occluders)
            if covered >= opts.occluded_cover:
                track.frames_occluded += 1
                continue                      # перекрыт: в кадре не рисуем
            frame_out.append(_restored_detection(track, frame, pred))
            track.frames_restored += 1
        out[frame] = frame_out
        closed = [t for t in active if t.closed]
        if closed:
            finished.extend(closed)
            active = [t for t in active if not t.closed]

    # закрытые в конце — тоже в отчёт
    finished.extend(active)

    # ---------- 5. голосование класса, мусор, итоговые объекты ----------
    # «Тень» длинного трека: короткий трек, который почти всё своё время сидит
    # на том же месте, что и уверенный объект, — это он же, посчитанный дважды
    # (типичный случай: слипшийся бокс успел завести себе 3–4 наблюдения).
    boxes_of: Dict[int, Dict[int, Tuple[int, int, int, int]]] = {}
    for frame, dets in out.items():
        for d in dets:
            if d.TrackId is not None:
                boxes_of.setdefault(int(d.TrackId), {})[frame] = _box(d)
    duplicates = set()
    for short in finished:
        mine = boxes_of.get(short.id) or {}
        if not mine or short.hits >= opts.confirm_hits:
            continue
        for long in finished:
            if long.id == short.id or long.hits < max(opts.confirm_hits, short.hits * 2):
                continue
            theirs = boxes_of.get(long.id) or {}
            same = sum(1 for f, box in mine.items()
                       if f in theirs and _iou(box, theirs[f]) >= opts.duplicate_iou)
            if same >= opts.duplicate_share * len(mine):
                duplicates.add(short.id)
                break

    tracks: List[TrackInfo] = []
    dropped = 0
    for track in finished:
        if track.id in duplicates:
            dropped += 1
            continue
        if track.frames_detected < max(2, opts.min_track_frames):
            dropped += 1
            continue
        name, confidence, votes = track.voted_class()
        median = track.median_size() or (float(track.last_box[2]), float(track.last_box[3]))
        best = track.best
        best.TrackId = track.id          # лучший кадр мог быть снят до присвоения номера
        best.ClassName = name
        info = TrackInfo(id=track.id, class_name=name, confidence=confidence, votes=votes,
                         median_w=median[0], median_h=median[1],
                         first_frame=track.first_frame, last_frame=track.last_frame,
                         frames_detected=track.frames_detected,
                         frames_restored=track.frames_restored,
                         frames_occluded=track.frames_occluded,
                         merges=track.merges, size_rejects=track.size_rejects, best=best)
        tracks.append(info)

    # выбрасываем детекции отброшенных треков и ставим класс трека на все его кадры
    keep_ids = {t.id for t in tracks}
    for frame, dets in out.items():
        kept = []
        for d in dets:
            if d.TrackId is not None and int(d.TrackId) not in keep_ids:
                continue
            kept.append(d)
        out[frame] = kept
    by_id = {t.id: t for t in tracks}
    for dets in out.values():
        for d in dets:
            if d.TrackId is None:
                continue
            info = by_id.get(int(d.TrackId))
            if info is None:
                continue
            d.ClassName = info.class_name
            d.TrackConfidence = info.confidence
            d.ClassVotes = dict(info.votes)

    tracks.sort(key=lambda t: t.first_frame)
    return TrackBuild(out, tracks, dropped, len(duplicates))


def _size_change_confirmed(track: _Track, opts: TrackOptions) -> bool:
    """Новый размер держится несколько кадров подряд? Тогда это правда, а не слияние."""
    if len(track.pending_size) < max(2, opts.grow_confirm):
        return False
    widths = [p[0] for p in track.pending_size]
    heights = [p[1] for p in track.pending_size]
    mw, mh = _median(widths), _median(heights)
    for w, h in track.pending_size:
        if abs(w - mw) / max(1.0, mw) > opts.grow_tolerance:
            return False
        if abs(h - mh) / max(1.0, mh) > opts.grow_tolerance:
            return False
    return True


def _restored_detection(track: _Track, frame: int, box) -> Detection:
    """Кадр без детекции: бокс по треку, класс — из голосования, полигон сдвинут."""
    src = track.last_det
    name, confidence, votes = track.voted_class()
    det = src.copy()
    det.TrackId = track.id
    det.ClassName = name
    det.X, det.Y, det.Width, det.Height = int(box[0]), int(box[1]), int(box[2]), int(box[3])
    det.FrameIndex = frame
    det.IsRestored = True
    det.IsWeak = False
    det.TrackConfidence = confidence
    det.ClassVotes = votes
    if det.MaskPolygon:
        # полигон последнего реального кадра сдвигаем на смещение объекта и
        # подтягиваем по размеру: в режимах «контур»/«маска» восстановленный
        # объект остаётся маской, а не превращается в пустой бокс
        dx = det.X - int(src.X)
        dy = det.Y - int(src.Y)
        polygon = list(det.MaskPolygon)
        for i in range(0, len(polygon) - 1, 2):
            polygon[i] += dx
            polygon[i + 1] += dy
        if src.Width > 1 and src.Height > 1:
            k = math.sqrt((det.Width * det.Height) /
                          float(src.Width * src.Height))
            k = min(1.25, max(0.80, k))       # сильно не растягиваем: форма врёт
            if abs(k - 1.0) > 0.03:
                cx = det.X + det.Width / 2.0
                cy = det.Y + det.Height / 2.0
                for i in range(0, len(polygon) - 1, 2):
                    polygon[i] = cx + (polygon[i] - cx) * k
                    polygon[i + 1] = cy + (polygon[i + 1] - cy) * k
        det.MaskPolygon = polygon
    return det
