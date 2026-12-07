"""История действий выбора для экспорта — порт Services/SelectionExportTimeline.cs.

Только явные действия пользователя. Правка на более раннем кадре заменяет
будущую ветку.
"""
from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .models import Detection
from .selection import SelectionItem, SelectionLogic


class SelectionExportTimeline:
    def __init__(self):
        self._events: List[Tuple[int, List[SelectionItem]]] = []

    @property
    def has_history(self) -> bool:
        return len(self._events) > 0

    HasHistory = has_history

    def clear(self) -> None:
        self._events.clear()

    Clear = clear

    def record(self, frame: int, items: Sequence[SelectionItem]) -> None:
        snapshot = [i.clone() for i in items]
        if not snapshot and not self.has_history:
            return
        frame = max(0, frame)
        self._events = [e for e in self._events if e[0] < frame]
        self._events.append((frame, snapshot))

    Record = record

    def snapshot(self) -> "Replay":
        return Replay([(f, [i.clone() for i in items]) for f, items in self._events])

    Snapshot = snapshot

    def describe(self):
        """Аналог Replay.Describe — манифест экспорта."""
        return [{"frame": f,
                 "selections": [{"selection_number": i.Number, "cls": i.ClassName,
                                 "anchor_frame": i.AnchorFrame,
                                 "box": {"x": i.AnchorX, "y": i.AnchorY,
                                         "w": i.AnchorW, "h": i.AnchorH}}
                                for i in items]}
                for f, items in self._events]


class Replay:
    """Повтор истории выбора поверх собственного трекера экспорта."""

    def __init__(self, events: List[Tuple[int, List[SelectionItem]]]):
        self._events = events
        self._cursor = 0
        self._anchors: Dict[object, SelectionItem] = {}
        self.Items: List[SelectionItem] = []

    @property
    def has_history(self) -> bool:
        return len(self._events) > 0

    HasHistory = has_history

    def describe(self):
        return [{"frame": f,
                 "selections": [{"selection_number": i.Number, "cls": i.ClassName,
                                 "anchor_frame": i.AnchorFrame,
                                 "box": {"x": i.AnchorX, "y": i.AnchorY,
                                         "w": i.AnchorW, "h": i.AnchorH}}
                                for i in items]}
                for f, items in self._events]

    Describe = describe

    def select(self, all_dets: List[Detection], frame: int, source_seconds: float,
               active: bool, reanchor: Optional[Callable[[Detection], None]] = None
               ) -> List[Detection]:
        for d in all_dets:
            d.FrameIndex = frame
        if not self.has_history:
            return all_dets
        changed = self.advance(frame)
        used = set()
        for item in changed:
            ranked = sorted(
                [(d, SelectionLogic.iou(d.X, d.Y, d.Width, d.Height,
                                        item.AnchorX, item.AnchorY,
                                        item.AnchorW, item.AnchorH))
                 for d in all_dets if d.ClassName == item.ClassName and id(d) not in used],
                key=lambda p: p[1], reverse=True)
            if (frame != item.AnchorFrame or not ranked or ranked[0][1] < .5 or
                    (len(ranked) > 1 and ranked[0][1] - ranked[1][1] < .12)):
                continue
            candidate = ranked[0][0]
            used.add(id(candidate))
            confirmed = list(item.ConfirmedAppearances)
            # Новые ID трекера принадлежат этому повтору, а не исходному прогону просмотра.
            SelectionLogic.rebind(item, candidate)
            item.ConfirmedAppearances = confirmed
            if reanchor is not None:
                reanchor(candidate)
        SelectionLogic.apply(all_dets, self.Items, active,
                             observation_frame=frame, source_seconds=source_seconds)
        return [d for d in all_dets if d.IsSelected]

    Select = select

    def advance(self, frame: int) -> List[SelectionItem]:
        changed: List[SelectionItem] = []
        while self._cursor < len(self._events) and self._events[self._cursor][0] <= frame:
            _frame, action_items = self._events[self._cursor]
            self._cursor += 1
            action_keys = {i.Key for i in action_items}
            self.Items = [i for i in self.Items if i.Key in action_keys]
            for saved in action_items:
                previous = next((i for i in self.Items if i.Key == saved.Key), None)
                anchor = self._anchors.get(saved.Key)
                if (previous is not None and anchor is not None and
                        anchor.AnchorFrame == saved.AnchorFrame and
                        anchor.AnchorX == saved.AnchorX and anchor.AnchorY == saved.AnchorY and
                        anchor.AnchorW == saved.AnchorW and anchor.AnchorH == saved.AnchorH and
                        anchor.Appearance is saved.Appearance):
                    continue
                if previous is not None:
                    self.Items.remove(previous)
                self._anchors[saved.Key] = saved.clone()
                copy = saved.clone()
                SelectionLogic.reset_for_replay(copy)
                self.Items.append(copy)
                changed.append(copy)
        return [i for i in changed if i in self.Items]

    Advance = advance
