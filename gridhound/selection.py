"""Логика ручного выбора объектов и «захвата» выбора на следующих кадрах.

Порт Services/SelectionLogic.cs — без GUI/OpenCV, чтобы тестировалось отдельно.
"""
from __future__ import annotations

import itertools
import math
import threading
import uuid
from enum import Enum
from typing import Iterable, List, Optional, Sequence

from .edge_geometry import EdgeGeometry
from .models import Detection


class SelectionState(Enum):
    Tracked = 0
    TemporarilyLost = 1
    Ambiguous = 2
    AwaitingReselection = 3


_next_number_lock = threading.Lock()
_next_number_counter = itertools.count(1)


def _next_selection_number() -> int:
    with _next_number_lock:
        return next(_next_number_counter)


class SelectionItem:
    """Один «ручной выбор» (S1, S2, ...), который сопровождается на кадрах."""

    def __init__(self):
        self.Key             = uuid.uuid4()
        self.Number          = _next_selection_number()
        self.ClassName: Optional[str] = None
        self.X = self.Y = self.W = self.H = 0
        self.FrameWidth = self.FrameHeight = self.FullWidth = self.FullHeight = 0
        self.EdgeAppearance: Optional[List[float]] = None
        self.LastTrackId = -1
        self.LastMatched = True
        self.State = SelectionState.Tracked
        self.AnchorFrame = 0
        self.AnchorX = self.AnchorY = self.AnchorW = self.AnchorH = 0
        self.Appearance: Optional[List[float]] = None
        self.RecentAppearance: Optional[List[float]] = None
        self.ConfirmedAppearances: List[List[float]] = []
        self.LastObservedFrame = -1
        self.LastConfirmedFrame = -1
        self.LastConfirmedClock = math.nan
        self.LastObservedClock = math.nan
        self.VelocityX = 0.0
        self.VelocityY = 0.0
        self.HasVelocity = False
        self.PendingTrackId = -1
        self.PendingCount = 0
        self.PendingFrame = -1
        self.PendingBorderlineUsed = False
        self.PendingX = self.PendingY = self.PendingW = self.PendingH = 0
        self.PendingClock = math.nan
        self.PendingVelocityX = 0.0
        self.PendingVelocityY = 0.0
        self.KnownOtherIds: set = set()

    # ---------------------------------------------------------------- фабрики
    @staticmethod
    def from_detection(d: Detection) -> "SelectionItem":
        item = SelectionItem()
        SelectionLogic.rebind(item, d)
        return item

    From = from_detection

    def clone(self) -> "SelectionItem":
        copy = SelectionItem.__new__(SelectionItem)
        copy.__dict__.update(self.__dict__)
        copy.KnownOtherIds = set(self.KnownOtherIds)
        copy.ConfirmedAppearances = list(self.ConfirmedAppearances)
        return copy

    Clone = clone

    @property
    def summary(self) -> str:
        return f"S{self.Number} · {self.ClassName}: {SelectionLogic.state_text(self.State)}"

    Summary = summary


class SelectionLogic:
    IOU_THRESH = 0.30  # порог IoU для повторного сопоставления выбора (без трека)

    # ------------------------------------------------------------- состояния
    @staticmethod
    def state_text(state: SelectionState) -> str:
        return {
            SelectionState.Tracked: "сопровождается",
            SelectionState.TemporarilyLost: "временно потерян",
            SelectionState.Ambiguous: "неоднозначность",
            SelectionState.AwaitingReselection: "нужен повторный выбор",
        }.get(state, "нужен повторный выбор")

    StateText = state_text

    # ------------------------------------------------- явные действия пользователя
    @staticmethod
    def rebind(it: SelectionItem, d: Detection) -> None:
        """Явное уточнение пользователем; сохраняет номер и Key."""
        if it.ClassName is not None and it.ClassName != d.ClassName:
            it.ConfirmedAppearances.clear()
        if d.Appearance is not None:
            sample = list(d.Appearance)
            if (not it.ConfirmedAppearances or
                    all(SelectionLogic.appearance_similarity(a, sample) < .995
                        for a in it.ConfirmedAppearances)):
                it.ConfirmedAppearances.append(sample)
            if len(it.ConfirmedAppearances) > 8:
                it.ConfirmedAppearances.pop(1)
        it.FrameWidth = d.FrameWidth
        it.FrameHeight = d.FrameHeight
        it.FullWidth = d.Width
        it.FullHeight = d.Height
        it.EdgeAppearance = None
        it.ClassName = d.ClassName
        it.X, it.Y, it.W, it.H = d.X, d.Y, d.Width, d.Height
        it.AnchorX, it.AnchorY, it.AnchorW, it.AnchorH = d.X, d.Y, d.Width, d.Height
        it.AnchorFrame = d.FrameIndex
        it.Appearance = d.Appearance
        it.RecentAppearance = d.Appearance
        it.LastTrackId = d.TrackId if d.TrackId is not None else -1
        it.LastMatched = True
        it.State = SelectionState.Tracked
        it.LastObservedFrame = -1
        it.LastConfirmedFrame = d.FrameIndex
        it.LastConfirmedClock = d.SourceSeconds if math.isfinite(d.SourceSeconds) else d.FrameIndex
        it.LastObservedClock = math.nan
        it.VelocityX = it.VelocityY = 0.0
        it.HasVelocity = False
        it.PendingCount = 0
        it.PendingBorderlineUsed = False
        it.PendingTrackId = -1
        it.PendingFrame = -1
        it.PendingClock = math.nan
        it.PendingVelocityX = it.PendingVelocityY = 0.0
        it.KnownOtherIds.clear()

    Rebind = rebind

    @staticmethod
    def start_new_tracking_epoch(it: SelectionItem, frame: int) -> None:
        it.EdgeAppearance = None
        it.LastTrackId = -1
        it.LastMatched = False
        it.State = SelectionState.TemporarilyLost
        it.LastObservedFrame = -1
        it.LastConfirmedFrame = frame
        it.LastConfirmedClock = math.nan
        it.LastObservedClock = math.nan
        it.VelocityX = it.VelocityY = 0.0
        it.HasVelocity = False
        it.PendingCount = 0
        it.PendingBorderlineUsed = False
        it.PendingTrackId = -1
        it.PendingFrame = -1
        it.PendingClock = math.nan
        it.PendingVelocityX = it.PendingVelocityY = 0.0
        it.KnownOtherIds.clear()

    StartNewTrackingEpoch = start_new_tracking_epoch

    @staticmethod
    def reset_for_replay(it: SelectionItem) -> None:
        it.RecentAppearance = it.Appearance
        it.EdgeAppearance = None
        it.FullWidth = it.AnchorW
        it.FullHeight = it.AnchorH
        it.X, it.Y, it.W, it.H = it.AnchorX, it.AnchorY, it.AnchorW, it.AnchorH
        it.LastTrackId = -1
        it.LastMatched = True
        it.State = SelectionState.Tracked
        it.LastObservedFrame = -1
        it.LastConfirmedFrame = it.AnchorFrame
        it.LastConfirmedClock = math.nan
        it.LastObservedClock = math.nan
        it.VelocityX = it.VelocityY = 0.0
        it.HasVelocity = False
        it.PendingCount = 0
        it.PendingBorderlineUsed = False
        it.PendingTrackId = -1
        it.PendingFrame = -1
        it.PendingClock = math.nan
        it.PendingVelocityX = it.PendingVelocityY = 0.0
        it.KnownOtherIds.clear()

    ResetForReplay = reset_for_replay

    # ------------------------------------------------------------------ hit-test
    @staticmethod
    def point_in_polygon(poly: Optional[Sequence[float]], px: float, py: float) -> bool:
        """Луч-кастинг: poly — плоский массив пар x,y."""
        if poly is None or len(poly) < 6:
            return False
        inside = False
        n = len(poly) // 2
        j = n - 1
        for i in range(n):
            xi, yi = poly[2 * i], poly[2 * i + 1]
            xj, yj = poly[2 * j], poly[2 * j + 1]
            if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / (yj - yi) + xi):
                inside = not inside
            j = i
        return inside

    PointInPolygon = point_in_polygon

    @staticmethod
    def hit_detection(d: Optional[Detection], px: float, py: float) -> bool:
        """Хит-тест детекции: сначала маска (полигон), иначе — бокс."""
        if d is None:
            return False
        if d.MaskPolygon is not None and SelectionLogic.point_in_polygon(d.MaskPolygon, px, py):
            return True
        return d.X <= px <= d.X + d.Width and d.Y <= py <= d.Y + d.Height

    HitDetection = hit_detection

    @staticmethod
    def _in_poly(d: Detection, px: float, py: float) -> bool:
        return d.MaskPolygon is not None and SelectionLogic.point_in_polygon(d.MaskPolygon, px, py)

    @staticmethod
    def hit_test(dets: Optional[Sequence[Detection]], px: float, py: float) -> int:
        """Индекс объекта под точкой: (1) внутри маски, (2) меньшая площадь, (3) выше conf."""
        if dets is None:
            return -1
        best = -1
        best_score = 2
        best_area = math.inf
        best_conf = -1.0
        for i, d in enumerate(dets):
            if not SelectionLogic.hit_detection(d, px, py):
                continue
            score = 0 if SelectionLogic._in_poly(d, px, py) else 1
            area = float(max(1, d.Width) * max(1, d.Height))
            better = (best == -1 or score < best_score or
                      (score == best_score and area < best_area) or
                      (score == best_score and abs(area - best_area) < 1e-6 and d.Confidence > best_conf))
            if better:
                best, best_score, best_area, best_conf = i, score, area, d.Confidence
        return best

    HitTest = hit_test

    # ------------------------------------------------------------------ метрики
    @staticmethod
    def iou(ax: int, ay: int, aw: int, ah: int,
            bx: int, by: int, bw: int, bh: int) -> float:
        ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
        iy = max(0, min(ay + ah, by + bh) - max(ay, by))
        inter = ix * iy
        uni = aw * ah + bw * bh - inter
        return inter / uni if uni > 0 else 0.0

    Iou = iou

    @staticmethod
    def appearance_similarity(a: Optional[Sequence[float]],
                              b: Optional[Sequence[float]]) -> float:
        if a is None or b is None or len(a) != len(b):
            return 0.0
        total = 0.0
        for i in range(len(a)):
            prod = a[i] * b[i]
            if prod > 0:
                total += math.sqrt(prod)
        return min(1.0, total)

    AppearanceSimilarity = appearance_similarity

    @staticmethod
    def same_item(d: Optional[Detection], it: Optional[SelectionItem]) -> bool:
        """Тот же ли это объект, что и сохранённый выбор: класс + (TrackId или IoU)."""
        if it is None or d is None:
            return False
        if (d.ClassName or "").lower() != (it.ClassName or "").lower():
            return False
        if it.LastTrackId > 0 and d.TrackId is not None and d.TrackId > 0:
            return d.TrackId == it.LastTrackId
        return SelectionLogic.iou(d.X, d.Y, d.Width, d.Height, it.X, it.Y, it.W, it.H) >= SelectionLogic.IOU_THRESH

    SameItem = same_item

    # -------------------------------------------------------------------- Apply
    @staticmethod
    def apply(dets: Optional[Sequence[Detection]], items: Optional[List[SelectionItem]],
              active_reacquisition: bool = False, advance: bool = True,
              observation_frame: int = -1, source_seconds: float = math.nan) -> int:
        """Пометить IsSelected те детекции, что совпали с выбором; обновить боксы/TrackId.

        Один item = максимум одна детекция за кадр. Возвращает количество
        сопровождаемых выборов на этом кадре.
        """
        if dets is None or items is None:
            return 0
        for d in dets:
            d.IsSelected = False
            d.SelectionKey = None
            d.SelectionNumber = None

        # Повторная отрисовка/переанализ не добавляет доказательств и не меняет личность.
        if not advance:
            visible = 0
            for it in items:
                if it.LastMatched and it.State == SelectionState.Tracked:
                    for d in dets:
                        if (not d.IsSelected and SelectionLogic.same_item(d, it) and
                                SelectionLogic.iou(d.X, d.Y, d.Width, d.Height,
                                                   it.X, it.Y, it.W, it.H) >= 0.5):
                            SelectionLogic._tag(d, it)
                            visible += 1
                            break
            return visible

        frame = observation_frame
        if frame < 0:
            for d in dets:
                frame = max(frame, d.FrameIndex)
        if not math.isfinite(source_seconds):
            for d in dets:
                if math.isfinite(d.SourceSeconds):
                    source_seconds = d.SourceSeconds
                    break
        timed = math.isfinite(source_seconds)
        clock = source_seconds if timed else frame

        proposed = [-1] * len(items)
        fresh = [False] * len(items)
        borderline = [False] * len(items)
        edge_continuations = [False] * len(items)
        short_recoveries = [False] * len(items)

        for i in range(len(items)):
            it = items[i]
            # Пустые наблюдения — это потери; повторные непустые кадры не новое доказательство.
            if frame >= 0 and frame <= it.LastObservedFrame:
                continue
            fresh[i] = True
            if frame >= 0:
                it.LastObservedFrame = frame
            if timed and math.isfinite(it.LastObservedClock) and clock <= it.LastObservedClock:
                fresh[i] = False
                continue
            if clock >= 0:
                it.LastObservedClock = clock
            if not math.isfinite(it.LastConfirmedClock):
                it.LastConfirmedClock = clock
            was_tracked = it.LastMatched and it.State == SelectionState.Tracked
            it.LastMatched = False
            if it.State == SelectionState.AwaitingReselection:
                continue
            gap = max(0.0, clock - it.LastConfirmedClock)
            if clock >= 0 and gap > (3.0 if timed else 90):
                it.State = SelectionState.AwaitingReselection
                it.PendingCount = 0
                continue
            # ID, уже наблюдавшиеся рядом с выбранным треком, — это соседи, а не новая личность.
            original_track = None
            for d in dets:
                if d.TrackId == it.LastTrackId and d.ClassName == it.ClassName:
                    original_track = d
            if was_tracked and it.LastTrackId > 0 and original_track is not None:
                for d in dets:
                    if (d.TrackId is not None and d.TrackId != it.LastTrackId and
                            d.ClassName == it.ClassName and
                            SelectionLogic.iou(d.X, d.Y, d.Width, d.Height,
                                               original_track.X, original_track.Y,
                                               original_track.Width, original_track.Height) < .05):
                        it.KnownOtherIds.add(d.TrackId)
            horizon = min(gap, 1.0 if timed else 30)
            predicted_x = it.X + int(round(it.VelocityX * horizon))
            predicted_y = it.Y + int(round(it.VelocityY * horizon))
            best = -1
            best_borderline = False
            best_edge = False
            best_short = False
            best_score = -1.0
            second = -1.0

            for k in range(len(dets)):
                d = dets[k]
                if (d.ClassName or "").lower() != (it.ClassName or "").lower():
                    continue
                same = it.LastTrackId > 0 and d.TrackId is not None and d.TrackId == it.LastTrackId
                owned_by_other = False
                for owner in items:
                    if (owner.Key != it.Key and owner.LastTrackId > 0 and
                            d.TrackId is not None and d.TrackId == owner.LastTrackId):
                        owned_by_other = True
                if owned_by_other:
                    continue
                if not same and d.TrackId is not None and d.TrackId in it.KnownOtherIds:
                    continue
                search_x, search_y = predicted_x, predicted_y
                if (it.PendingCount > 0 and
                        (d.TrackId if d.TrackId is not None else -1) == it.PendingTrackId and
                        math.isfinite(it.PendingClock)):
                    pending_dt = min(max(clock - it.PendingClock, 0), .5 if timed else 15)
                    local_x = it.PendingX + int(round(it.PendingVelocityX * pending_dt))
                    local_y = it.PendingY + int(round(it.PendingVelocityY * pending_dt))
                    if abs(local_x - predicted_x) <= it.W * 2 and abs(local_y - predicted_y) <= it.H * 2:
                        search_x, search_y = local_x, local_y
                iou = SelectionLogic.iou(d.X, d.Y, d.Width, d.Height,
                                         search_x, search_y, it.W, it.H)
                wr = d.Width / max(1, it.W)
                hr = d.Height / max(1, it.H)
                dx = abs((d.X + d.Width / 2.0) - (search_x + it.W / 2.0)) / max(1, it.W)
                dy = abs((d.Y + d.Height / 2.0) - (search_y + it.H / 2.0)) / max(1, it.H)
                previous = Detection(ClassName=it.ClassName, X=it.X, Y=it.Y, Width=it.W,
                                     Height=it.H, FrameWidth=it.FrameWidth,
                                     FrameHeight=it.FrameHeight)
                edge = (same and timed and
                        EdgeGeometry.try_match(previous, d, it.FullWidth, it.FullHeight, gap)[0] and
                        EdgeGeometry.isolated(d, dets, it.FullWidth, it.FullHeight) and
                        d.Appearance is not None and
                        SelectionLogic.appearance_similarity(
                            d.Appearance,
                            it.EdgeAppearance or it.RecentAppearance or it.Appearance) >= .85)
                # Обычная геометрия не меняется вдали от подтверждённого продолжения у границы.
                if not edge and (wr < 0.60 or wr > 1.55 or hr < 0.60 or hr > 1.55 or
                                 dx > 0.8 or dy > 0.8):
                    continue
                appearance = d.Appearance is not None and it.Appearance is not None
                original_sim = SelectionLogic.appearance_similarity(d.Appearance, it.Appearance)
                sim = SelectionLogic.appearance_similarity(
                    d.Appearance, it.RecentAppearance or it.Appearance)
                # Альтернативные образцы дают только явные подтверждения пользователя.
                for reference in it.ConfirmedAppearances:
                    confirmed = SelectionLogic.appearance_similarity(d.Appearance, reference)
                    original_sim = max(original_sim, confirmed)
                    sim = max(sim, confirmed)
                initialising = (same and timed and not it.HasVelocity and
                                it.LastConfirmedFrame == it.AnchorFrame and gap > 0 and gap <= .4 and
                                not d.IsWeakContinuation and appearance and
                                original_sim >= .90 and sim >= .90 and
                                wr >= .65 and hr >= .65 and not EdgeGeometry.touches(d) and
                                EdgeGeometry.isolated(d, dets, it.W, it.H))
                required_iou = ((.10 if initialising else .15) if same
                                else (.30 if active_reacquisition else .40))
                if not edge and iou < required_iou:
                    continue
                required_sim = (.75 if same else (.88 if active_reacquisition else .92))
                marginal = False
                if appearance and original_sim < .60:
                    continue
                if appearance and sim < required_sim:
                    # Одно около-пороговое наблюдение может удержать (но не продвинуть и не
                    # завершить) уже начатую последовательность восстановления.
                    marginal = (not same and not d.IsWeakContinuation and
                                it.PendingCount >= 2 and not it.PendingBorderlineUsed and
                                d.TrackId == it.PendingTrackId and
                                0 < clock - it.PendingClock <= (.5 if timed else 15) and
                                sim >= required_sim - .015 and
                                SelectionLogic.iou(d.X, d.Y, d.Width, d.Height,
                                                   it.PendingX, it.PendingY,
                                                   it.PendingW, it.PendingH) >= .30)
                    if not marginal:
                        continue
                if not same and it.LastTrackId > 0 and not appearance:
                    continue
                short_recovery = (same and timed and gap > 0 and gap <= .5 and
                                  iou >= .45 and .75 <= wr <= 1.33 and .75 <= hr <= 1.33 and
                                  appearance and original_sim >= .65 and sim >= .90 and
                                  EdgeGeometry.isolated(d, dets, it.W, it.H))
                score = 0.65 * iou + 0.35 * (sim if appearance else iou) + (0.30 if same else 0)
                if score > best_score:
                    second = best_score
                    best_score = score
                    best = k
                    best_borderline = marginal
                    best_edge = edge
                    best_short = short_recovery
                else:
                    second = max(second, score)

            if best < 0:
                it.State = SelectionState.TemporarilyLost
                it.PendingCount = 0
                it.PendingFrame = -1
                continue
            if second >= 0 and best_score - second < 0.12:
                it.State = SelectionState.Ambiguous
                it.PendingCount = 0
                it.PendingFrame = -1
                continue
            proposed[i] = best
            borderline[i] = best_borderline
            edge_continuations[i] = best_edge
            short_recoveries[i] = best_short

        matched = 0
        for i in range(len(items)):
            it = items[i]
            if not fresh[i]:
                # Повторные кадры могут показать принятое наблюдение, но не подтвердить восстановление.
                if it.LastMatched and it.State == SelectionState.Tracked:
                    for d in dets:
                        if (not d.IsSelected and SelectionLogic.same_item(d, it) and
                                SelectionLogic.iou(d.X, d.Y, d.Width, d.Height,
                                                   it.X, it.Y, it.W, it.H) >= 0.5):
                            SelectionLogic._tag(d, it)
                            matched += 1
                            break
                continue
            k = proposed[i]
            if k < 0:
                continue
            contested = False
            for j in range(len(items)):
                if j != i and proposed[j] == k:
                    contested = True
            if contested:
                it.State = SelectionState.Ambiguous
                it.PendingCount = 0
                continue
            candidate = dets[k]
            continuing = ((it.State == SelectionState.Tracked or edge_continuations[i]) and
                          (it.LastTrackId <= 0 or candidate.TrackId == it.LastTrackId))
            if not continuing:
                tid = candidate.TrackId if candidate.TrackId is not None else -1
                previous_count = it.PendingCount
                consistent = (it.PendingCount > 0 and it.PendingTrackId == tid and
                              SelectionLogic.iou(candidate.X, candidate.Y,
                                                 candidate.Width, candidate.Height,
                                                 it.PendingX, it.PendingY,
                                                 it.PendingW, it.PendingH) >= 0.30)
                pending_elapsed = clock - it.PendingClock
                if consistent and pending_elapsed > 0:
                    it.PendingVelocityX = (candidate.X - it.PendingX) / pending_elapsed
                    it.PendingVelocityY = (candidate.Y - it.PendingY) / pending_elapsed
                else:
                    it.PendingVelocityX = it.PendingVelocityY = 0.0
                if not consistent:
                    it.PendingBorderlineUsed = False
                it.PendingClock = clock
                it.PendingCount = it.PendingCount + 1 if consistent else 1
                it.PendingTrackId = tid
                it.PendingFrame = frame
                it.PendingX, it.PendingY = candidate.X, candidate.Y
                it.PendingW, it.PendingH = candidate.Width, candidate.Height
                it.State = SelectionState.Ambiguous
                if borderline[i]:
                    it.PendingCount = previous_count
                    it.PendingBorderlineUsed = True
                    continue
                # Два независимых наблюдения — только для туго проверенного короткого
                # разрыва с ТЕМ ЖЕ ID. Новые ID и неуверенные кандидаты идут обычной политикой.
                required = 2 if short_recoveries[i] else (3 if active_reacquisition else 4)
                if it.PendingCount < required:
                    continue
            SelectionLogic._tag(candidate, it)
            elapsed = clock - it.LastConfirmedClock
            if 0 < elapsed <= (1.0 if timed else 30):
                vx = (candidate.X + candidate.Width / 2.0 - it.X - it.W / 2.0) / elapsed
                vy = (candidate.Y + candidate.Height / 2.0 - it.Y - it.H / 2.0) / elapsed
                # Неправдоподобные измерения не задают длинную экстраполяцию.
                max_speed_x = max(1, it.W) * (8 if timed else 1)
                max_speed_y = max(1, it.H) * (8 if timed else 1)
                vx = min(max(vx, -max_speed_x), max_speed_x)
                vy = min(max(vy, -max_speed_y), max_speed_y)
                motion_alpha = 1 - math.exp(-elapsed / .12) if timed else .5
                it.VelocityX = ((1 - motion_alpha) * it.VelocityX + motion_alpha * vx
                                if it.HasVelocity else vx)
                it.VelocityY = ((1 - motion_alpha) * it.VelocityY + motion_alpha * vy
                                if it.HasVelocity else vy)
                it.HasVelocity = True
            # Медленная адаптация только на изолированном, сильном, геометрически принятом наблюдении.
            isolated = True
            for other in dets:
                if (other is not candidate and other.ClassName == candidate.ClassName and
                        SelectionLogic.iou(candidate.X, candidate.Y, candidate.Width,
                                           candidate.Height, other.X, other.Y,
                                           other.Width, other.Height) > .05):
                    isolated = False
            if (continuing and isolated and not EdgeGeometry.touches(candidate) and
                    not candidate.IsWeakContinuation and candidate.Appearance is not None and
                    SelectionLogic.appearance_similarity(
                        candidate.Appearance, it.RecentAppearance or it.Appearance) > .85):
                reference = it.RecentAppearance or it.Appearance
                if reference is not None and len(reference) == len(candidate.Appearance):
                    next_hist = [0.0] * len(reference)
                    alpha = min(max(1 - math.exp(-max(0.0, elapsed) / (.5 if timed else 12)), 0), .35)
                    for h in range(len(next_hist)):
                        next_hist[h] = (1 - alpha) * reference[h] + alpha * candidate.Appearance[h]
                    it.RecentAppearance = next_hist
            if EdgeGeometry.touches(candidate):
                if it.EdgeAppearance is None:
                    it.EdgeAppearance = it.RecentAppearance or it.Appearance
            else:
                it.FullWidth = candidate.Width
                it.FullHeight = candidate.Height
                it.EdgeAppearance = None
            it.FrameWidth = candidate.FrameWidth
            it.FrameHeight = candidate.FrameHeight
            it.LastConfirmedClock = clock
            it.X, it.Y, it.W, it.H = candidate.X, candidate.Y, candidate.Width, candidate.Height
            it.LastTrackId = candidate.TrackId if candidate.TrackId is not None else -1
            it.LastMatched = True
            it.State = SelectionState.Tracked
            it.LastConfirmedFrame = frame
            it.PendingCount = 0
            it.PendingBorderlineUsed = False
            matched += 1
        return matched

    Apply = apply

    @staticmethod
    def _tag(d: Detection, it: SelectionItem) -> None:
        d.IsSelected = True
        d.SelectionKey = it.Key
        d.SelectionNumber = it.Number

    # --------------------------------------------- чекбокс/клик по списку DETECTIONS
    @staticmethod
    def set_selection(items: Optional[List[SelectionItem]], d: Optional[Detection],
                      on: bool) -> bool:
        """Явная установка флага «следить» для объекта (чекбокс в списке DETECTIONS)."""
        if items is None or d is None:
            return False
        idx = -1
        for i in range(len(items)):
            if SelectionLogic.same_item(d, items[i]):
                idx = i
                break
        if on:
            if idx >= 0:
                return False
            items.append(SelectionItem.from_detection(d))
            return True
        if idx < 0:
            return False
        items.pop(idx)
        return True

    set_ = set_selection
    Set = set_selection

    @staticmethod
    def toggle(items: Optional[List[SelectionItem]], d: Optional[Detection],
               additive: bool) -> int:
        """Клик: обычный — «только этот объект» (повтор по единственному — сброс),
        Ctrl+клик — добавить/убрать. Возвращает размер выбора после действия."""
        if items is None or d is None:
            return len(items) if items is not None else 0
        idx = -1
        for i in range(len(items)):
            if SelectionLogic.same_item(d, items[i]):
                idx = i
                break
        # обычный клик по единственному выбранному = снять выбор
        if not additive and idx >= 0 and len(items) == 1:
            items.clear()
            return 0
        if not additive:
            items.clear()
        if additive and idx >= 0:
            items.pop(idx)  # ctrl+клик по выбранному — убрать
        else:
            items.append(SelectionItem.from_detection(d))  # добавить / зафиксировать
        return len(items)

    Toggle = toggle


# Удобные псевдонимы в стиле C#-статиков
state_text = SelectionLogic.state_text
rebind = SelectionLogic.rebind
apply = SelectionLogic.apply
toggle = SelectionLogic.toggle
iou = SelectionLogic.iou
appearance_similarity = SelectionLogic.appearance_similarity
same_item = SelectionLogic.same_item
