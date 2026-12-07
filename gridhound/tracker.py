"""SORT-трекер — порт Services/TrackerService.cs.

Сопоставление: Kalman-предсказание + IoU/похожесть внешнего вида + венгерский
алгоритм. Дополнительные ветки (bootstrap / local-strong / edge) включаются
только при наличии времени источника (видео).
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence

from .edge_geometry import EdgeGeometry
from .hungarian import find_matches
from .kalman import KalmanFilter
from .models import Detection
from .selection import SelectionLogic

NEG_INF = float("-inf")


class SortTrack:
    def __init__(self):
        self.Id: int = 0
        self.ClassName: Optional[str] = None
        self.LastDetection: Optional[Detection] = None
        self.ReferenceAppearance: Optional[List[float]] = None
        self.EdgeAppearance: Optional[List[float]] = None
        self.FullWidth: int = 0
        self.FullHeight: int = 0
        self.Age: int = 0
        self.MissedSeconds: float = 0.0
        self.HitStreak: int = 0
        self.KalmanFilter = KalmanFilter()

    def predict(self, dt: float = 1.0) -> None:
        self.KalmanFilter.predict(dt)

    Predict = predict

    def update(self, detection: Detection) -> None:
        if EdgeGeometry.touches(detection):
            if self.EdgeAppearance is None:
                self.EdgeAppearance = self.LastDetection.Appearance
        else:
            self.FullWidth = detection.Width
            self.FullHeight = detection.Height
            self.EdgeAppearance = None
        self.LastDetection = detection
        self.HitStreak += 1
        self.Age = 0
        self.MissedSeconds = 0.0
        self.KalmanFilter.update(detection.X + detection.Width / 2.0,
                                 detection.Y + detection.Height / 2.0,
                                 detection.Width, detection.Height)

    Update = update


class TrackerService:
    def __init__(self, log_service=None):
        self._log_service = log_service
        self._active_tracks: List[SortTrack] = []
        self._next_track_id = 1
        self._last_time = math.nan

    # ------------------------------------------------------------------ update
    def update(self, detections: List[Detection], high_threshold: float = NEG_INF,
               low_threshold: float = NEG_INF, source_seconds: float = math.nan
               ) -> List[Detection]:
        """Сильные наблюдения связываются сначала; слабые лишь продолжают треки без пары."""
        timed = math.isfinite(source_seconds)
        if timed and math.isfinite(self._last_time) and source_seconds <= self._last_time:
            return []
        if timed:
            dt = source_seconds - self._last_time if math.isfinite(self._last_time) else 1.0 / 25
        else:
            dt = 1.0
        if timed:
            self._last_time = source_seconds

        for d in detections:
            d.TrackId = None
            d.IsWeakContinuation = False
            d.IsEdgeContinuation = False

        for t in self._active_tracks:
            t.MissedSeconds += dt
            t.Age += 1
            t.predict(min(dt, 3))

        if timed:
            self._active_tracks = [t for t in self._active_tracks if t.MissedSeconds <= 3.0]
        else:
            self._active_tracks = [t for t in self._active_tracks if t.Age <= 30]

        strong = [d for d in detections if d.Confidence >= high_threshold]
        weak = [d for d in detections
                if d.Confidence >= low_threshold and d.Confidence < high_threshold]
        available = list(self._active_tracks)
        result: List[Detection] = []

        self._associate(strong, available, result, False)
        if timed:
            self._associate_bootstrap(strong, available, result, detections)
            self._associate_local_strong(strong, available, result, detections)
            self._associate_edge(strong, available, result, detections, False)
            self._associate_edge(weak, available, result, detections, True)
        self._associate(weak, available, result, True)

        for d in strong:
            if d.TrackId is None:
                track = SortTrack()
                track.Id = self._next_track_id
                self._next_track_id += 1
                track.ClassName = d.ClassName
                track.LastDetection = d
                track.ReferenceAppearance = d.Appearance
                track.FullWidth = d.Width
                track.FullHeight = d.Height
                track.HitStreak = 1
                track.KalmanFilter.init(d.X + d.Width / 2.0, d.Y + d.Height / 2.0,
                                        d.Width, d.Height, timed)
                d.TrackId = track.Id
                self._active_tracks.append(track)
                result.append(d)
        return result

    Update = update

    # -------------------------------------------------------------- ассоциация
    @staticmethod
    def _associate(ds: List[Detection], tracks: List[SortTrack],
                   result: List[Detection], weak: bool) -> None:
        ds = [d for d in ds if d.TrackId is None]
        if not ds or not tracks:
            return
        costs = [[0.0] * len(tracks) for _ in range(len(ds))]
        for i, d in enumerate(ds):
            for j, t in enumerate(tracks):
                p = t.KalmanFilter.get_state()
                old = t.LastDetection
                iou = SelectionLogic.iou(
                    d.X, d.Y, d.Width, d.Height,
                    int(p[0] - p[2] / 2), int(p[1] - p[3] / 2),
                    max(1, int(p[2])), max(1, int(p[3])))
                wr = d.Width / max(1, old.Width)
                hr = d.Height / max(1, old.Height)
                app = d.Appearance is not None and t.ReferenceAppearance is not None
                sim = SelectionLogic.appearance_similarity(d.Appearance, t.ReferenceAppearance)
                allowed = ((d.ClassName or "").lower() == (t.ClassName or "").lower() and
                           0.55 <= wr <= 1.55 and 0.55 <= hr <= 1.55 and
                           iou >= (0.20 if weak else 0.25) and
                           (not app or sim >= (0.75 if weak else 0.60)))
                costs[i][j] = (.75 * (1 - iou) + .25 * (1 - sim if app else 1 - iou)) if allowed else 10.0
        assigned: List[SortTrack] = []
        for i, j in find_matches(costs, .8):
            d, t = ds[i], tracks[j]
            t.update(d)
            d.TrackId = t.Id
            d.IsWeakContinuation = weak
            result.append(d)
            assigned.append(t)
        for t in assigned:
            tracks.remove(t)

    # Первые разреженные наблюдения ещё не дают измеренной скорости. Разрешаем только
    # изолированное, взаимное, сильное совпадение, затем инициализируем скорость из
    # реального движения.
    @staticmethod
    def _associate_bootstrap(strong: List[Detection], tracks: List[SortTrack],
                             result: List[Detection], observations: List[Detection]) -> None:
        pairs = []
        for d in strong:
            if d.TrackId is not None:
                continue
            for t in tracks:
                old = t.LastDetection
                if (t.HitStreak < 1 or t.HitStreak >= 3 or t.MissedSeconds > .4 or
                        t.ClassName != d.ClassName or d.Appearance is None or
                        old.Appearance is None or t.ReferenceAppearance is None or
                        EdgeGeometry.touches(d) or EdgeGeometry.touches(old)):
                    continue
                wr = d.Width / max(1, old.Width)
                hr = d.Height / max(1, old.Height)
                if (wr < .65 or wr > 1.55 or hr < .65 or hr > 1.55 or
                        abs(d.X + d.Width / 2.0 - old.X - old.Width / 2.0) > .8 * old.Width or
                        abs(d.Y + d.Height / 2.0 - old.Y - old.Height / 2.0) > .8 * old.Height or
                        SelectionLogic.iou(d.X, d.Y, d.Width, d.Height,
                                           old.X, old.Y, old.Width, old.Height) < .10 or
                        SelectionLogic.appearance_similarity(d.Appearance, old.Appearance) < .90 or
                        SelectionLogic.appearance_similarity(d.Appearance, t.ReferenceAppearance) < .90 or
                        not EdgeGeometry.isolated(d, observations, old.Width, old.Height)):
                    continue
                pairs.append((d, t))
        for d, t in pairs:
            if sum(1 for p in pairs if p[0] is d) != 1 or sum(1 for p in pairs if p[1] is t) != 1:
                continue
            old = t.LastDetection
            elapsed = max(.001, t.MissedSeconds)
            vx = (d.X + d.Width / 2.0 - old.X - old.Width / 2.0) / elapsed
            vy = (d.Y + d.Height / 2.0 - old.Y - old.Height / 2.0) / elapsed
            vx = min(max(vx, -old.Width * 8.0), old.Width * 8.0)
            vy = min(max(vy, -old.Height * 8.0), old.Height * 8.0)
            t.update(d)
            t.KalmanFilter = KalmanFilter()
            t.KalmanFilter.init(d.X + d.Width / 2.0, d.Y + d.Height / 2.0,
                                d.Width, d.Height, True, vx, vy)
            d.TrackId = t.Id
            result.append(d)
            tracks.remove(t)

    # Короткий изолированный поворот может расходиться с предсказанием по скорости,
    # оставаясь близко к последнему реальному наблюдению. Слабым детекциям это нельзя.
    @staticmethod
    def _associate_local_strong(strong: List[Detection], tracks: List[SortTrack],
                                result: List[Detection], observations: List[Detection]) -> None:
        pairs = []
        for d in strong:
            if d.TrackId is not None:
                continue
            isolated = not any(
                o is not d and o.ClassName == d.ClassName and
                SelectionLogic.iou(o.X, o.Y, o.Width, o.Height,
                                   d.X, d.Y, d.Width, d.Height) > .05
                for o in observations)
            if not isolated:
                continue
            for t in tracks:
                old = t.LastDetection
                if (t.ClassName != d.ClassName or t.HitStreak < 3 or t.MissedSeconds > .5 or
                        d.Appearance is None or old.Appearance is None or
                        t.ReferenceAppearance is None):
                    continue
                wr = d.Width / max(1, old.Width)
                hr = d.Height / max(1, old.Height)
                iou = SelectionLogic.iou(d.X, d.Y, d.Width, d.Height,
                                         old.X, old.Y, old.Width, old.Height)
                if (wr < .6 or wr > 1.55 or hr < .6 or hr > 1.55 or iou < .20 or
                        abs(d.X + d.Width / 2.0 - old.X - old.Width / 2.0) > .8 * old.Width or
                        abs(d.Y + d.Height / 2.0 - old.Y - old.Height / 2.0) > .8 * old.Height or
                        SelectionLogic.appearance_similarity(d.Appearance, old.Appearance) < .90 or
                        SelectionLogic.appearance_similarity(d.Appearance, t.ReferenceAppearance) < .65):
                    continue
                if any(o.ClassName == d.ClassName and
                       SelectionLogic.iou(o.X, o.Y, o.Width, o.Height,
                                          d.X, d.Y, d.Width, d.Height) > .05
                       for o in result):
                    continue
                pairs.append((d, t))
        for d, t in pairs:
            if sum(1 for p in pairs if p[0] is d) != 1 or sum(1 for p in pairs if p[1] is t) != 1:
                continue
            old = t.LastDetection
            elapsed = max(.001, t.MissedSeconds)
            vx = (d.X + d.Width / 2.0 - old.X - old.Width / 2.0) / elapsed
            vy = (d.Y + d.Height / 2.0 - old.Y - old.Height / 2.0) / elapsed
            vx = min(max(vx, -old.Width * 8.0), old.Width * 8.0)
            vy = min(max(vy, -old.Height * 8.0), old.Height * 8.0)
            t.update(d)
            # Противоречащую скорость заменяем ограниченным измеренным локальным движением,
            # а не новым ID.
            t.KalmanFilter = KalmanFilter()
            t.KalmanFilter.init(d.X + d.Width / 2.0, d.Y + d.Height / 2.0,
                                d.Width, d.Height, True, vx, vy)
            d.TrackId = t.Id
            result.append(d)
            tracks.remove(t)

    @staticmethod
    def _associate_edge(candidates: List[Detection], tracks: List[SortTrack],
                        result: List[Detection], observations: List[Detection],
                        weak: bool) -> None:
        pairs = []
        for d in candidates:
            if d.TrackId is not None:
                continue
            for t in tracks:
                ok, _ = EdgeGeometry.try_match(t.LastDetection, d, t.FullWidth,
                                               t.FullHeight, t.MissedSeconds)
                if (t.HitStreak < 3 or not ok or d.Appearance is None or
                        t.ReferenceAppearance is None or
                        SelectionLogic.appearance_similarity(
                            d.Appearance,
                            t.EdgeAppearance if t.EdgeAppearance is not None
                            else t.LastDetection.Appearance) < .85 or
                        SelectionLogic.appearance_similarity(d.Appearance,
                                                             t.ReferenceAppearance) < .60 or
                        not EdgeGeometry.isolated(d, observations, t.FullWidth, t.FullHeight)):
                    continue
                pairs.append((d, t))
        for d, t in pairs:
            if sum(1 for p in pairs if p[0] is d) != 1 or sum(1 for p in pairs if p[1] is t) != 1:
                continue
            d.IsEdgeContinuation = True
            d.IsWeakContinuation = weak
            t.update(d)
            d.TrackId = t.Id
            # Видимые центры — не физический центр объекта. Не задаём искусственную
            # «наружную» скорость из меняющейся обрезанной ширины/высоты.
            t.KalmanFilter = KalmanFilter()
            t.KalmanFilter.init(d.X + d.Width / 2.0, d.Y + d.Height / 2.0,
                                d.Width, d.Height, True)
            result.append(d)
            tracks.remove(t)

    # ------------------------------------------------- явное уточнение пользователя
    def reanchor(self, d: Detection) -> None:
        """Явное уточнение обновляет движение и эталон внешнего вида трека."""
        for t in self._active_tracks:
            if t.Id == d.TrackId and t.ClassName == d.ClassName:
                t.LastDetection = d
                t.ReferenceAppearance = d.Appearance
                t.FullWidth = d.Width
                t.FullHeight = d.Height
                t.EdgeAppearance = None
                t.Age = 0
                t.MissedSeconds = 0.0
                t.KalmanFilter = KalmanFilter()
                t.KalmanFilter.init(d.X + d.Width / 2.0, d.Y + d.Height / 2.0,
                                    d.Width, d.Height, math.isfinite(d.SourceSeconds))
                return

    Reanchor = reanchor

    def get_active_track_count(self) -> int:
        return len(self._active_tracks)

    GetActiveTrackCount = get_active_track_count

    def reset(self) -> None:
        self._active_tracks.clear()
        self._next_track_id = 1
        self._last_time = math.nan

    Reset = reset
