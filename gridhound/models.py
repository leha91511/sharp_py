"""Модели данных — порт Models/*.cs (Detection, FrameData, SourceItem, CocoClasses, AppSettings).

Имена полей оставлены как в C#-версии (в snake_case), чтобы соответствие было
очевидным при построчном сравнении.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import List, Optional


# --------------------------------------------------------------------------- COCO
class CocoClasses:
    """Модели/CocoClasses.cs — 80 классов COCO в исходном порядке."""

    CLASSES = [
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
        "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
        "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
        "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis",
        "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
        "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork", "knife",
        "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
        "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed",
        "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
        "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
        "scissors", "teddy bear", "hair drier", "toothbrush",
    ]

    @staticmethod
    def get_class_name(index: int) -> str:
        if 0 <= index < len(CocoClasses.CLASSES):
            return CocoClasses.CLASSES[index]
        return f"Unknown_{index}"


# ------------------------------------------------------------------ AppSettings
@dataclass
class AppSettings:
    """Модели/AppSettings.cs."""

    confidence_threshold: float = 0.45
    nms_threshold: float = 0.45
    filter_class: str = "All"
    max_inference_freq: int = 10  # Детекция раз в N кадров


# -------------------------------------------------------------------- Detection
class Detection:
    """Модели/Detection.cs.

    В C# это ObservableObject (уведомления для WPF-биндингов). В Python роль
    уведомлений играет ``changed``/``property_changed`` — необязательный колбэк,
    который вызывают сеттеры, чтобы список в GUI перерисовал строку.
    """

    __slots__ = (
        "Id", "ClassName", "Confidence", "X", "Y", "Width", "Height", "TrackId",
        "MaskPolygon", "AnchorIdx", "FrameIndex", "IsSelected", "Appearance",
        "SelectionKey", "SelectionNumber", "FrameWidth", "FrameHeight",
        "IsEdgeContinuation", "IsWeakContinuation", "SourceSeconds", "Timestamp",
        # ---- состояние после сборки треков (постобработка поиска) ----
        "IsWeak",           # слабая детекция (< основного порога): живёт только у трека
        "IsRestored",       # кадр без детекции: бокс восстановлен по треку
        "IsOccluded",       # объект полностью закрыт другим — на кадре не рисуется
        "TrackConfidence",  # уверенность трека в своём классе (0..1)
        "ClassVotes",       # распределение голосов по классам: {класс: вес}
        "_property_changed",
    )

    def __init__(
        self,
        ClassName: str = "",
        Confidence: float = 0.0,
        X: int = 0,
        Y: int = 0,
        Width: int = 0,
        Height: int = 0,
        TrackId: Optional[int] = None,
        Id: int = 0,
        FrameIndex: int = 0,
        MaskPolygon: Optional[List[float]] = None,
        AnchorIdx: int = -1,
        IsSelected: bool = False,
        Appearance: Optional[List[float]] = None,
        SelectionKey=None,
        SelectionNumber: Optional[int] = None,
        FrameWidth: int = 0,
        FrameHeight: int = 0,
        IsEdgeContinuation: bool = False,
        IsWeakContinuation: bool = False,
        SourceSeconds: float = math.nan,
        Timestamp: Optional[datetime] = None,
        IsWeak: bool = False,
        IsRestored: bool = False,
        IsOccluded: bool = False,
        TrackConfidence: float = 1.0,
        ClassVotes=None,
    ):
        self.Id = Id
        self.ClassName = ClassName
        self.Confidence = Confidence
        self.X = X
        self.Y = Y
        self.Width = Width
        self.Height = Height
        self.TrackId = TrackId
        self.MaskPolygon = MaskPolygon
        self.AnchorIdx = AnchorIdx
        self.FrameIndex = FrameIndex
        self.IsSelected = IsSelected
        self.Appearance = Appearance
        self.SelectionKey = SelectionKey
        self.SelectionNumber = SelectionNumber
        self.FrameWidth = FrameWidth
        self.FrameHeight = FrameHeight
        self.IsEdgeContinuation = IsEdgeContinuation
        self.IsWeakContinuation = IsWeakContinuation
        self.SourceSeconds = SourceSeconds
        self.Timestamp = Timestamp
        self.IsWeak = IsWeak
        self.IsRestored = IsRestored
        self.IsOccluded = IsOccluded
        self.TrackConfidence = TrackConfidence
        self.ClassVotes = ClassVotes
        self._property_changed = None

    # --- аналог SetProperty/OnPropertyChanged ---
    def bind_changed(self, callback) -> None:
        self._property_changed = callback

    def _notify(self) -> None:
        cb = self._property_changed
        if cb is not None:
            cb(self)

    # --- копия (MainViewModel.CopyDetection) ---
    def copy(self) -> "Detection":
        d = Detection(
            ClassName=self.ClassName, Confidence=self.Confidence, X=self.X, Y=self.Y,
            Width=self.Width, Height=self.Height, TrackId=self.TrackId, Id=self.Id,
            FrameIndex=self.FrameIndex, MaskPolygon=self.MaskPolygon,
            AnchorIdx=self.AnchorIdx, IsSelected=self.IsSelected,
            Appearance=self.Appearance, SelectionKey=self.SelectionKey,
            SelectionNumber=self.SelectionNumber, FrameWidth=self.FrameWidth,
            FrameHeight=self.FrameHeight, IsEdgeContinuation=self.IsEdgeContinuation,
            IsWeakContinuation=self.IsWeakContinuation, SourceSeconds=self.SourceSeconds,
            Timestamp=self.Timestamp, IsWeak=self.IsWeak, IsRestored=self.IsRestored,
            IsOccluded=self.IsOccluded,
            TrackConfidence=self.TrackConfidence,
            ClassVotes=self.ClassVotes,
        )
        return d

    def update_from(self, d: "Detection") -> None:
        """Detection.UpdateFrom — переносит все поля и уведомляет строку списка."""
        self.FrameWidth = d.FrameWidth
        self.FrameHeight = d.FrameHeight
        self.IsEdgeContinuation = d.IsEdgeContinuation
        self.SourceSeconds = d.SourceSeconds
        self.IsWeakContinuation = d.IsWeakContinuation
        self.Id = d.Id
        self.ClassName = d.ClassName
        self.Confidence = d.Confidence
        self.X = d.X
        self.Y = d.Y
        self.Width = d.Width
        self.Height = d.Height
        self.TrackId = d.TrackId
        self.FrameIndex = d.FrameIndex
        self.Timestamp = d.Timestamp
        self.MaskPolygon = d.MaskPolygon
        self.Appearance = d.Appearance
        self.IsSelected = d.IsSelected
        self.SelectionKey = d.SelectionKey
        self.SelectionNumber = d.SelectionNumber
        self._notify()

    # --- строки для списков ---
    @property
    def display_line(self) -> str:
        if self.SelectionNumber is not None:
            track = "—" if self.TrackId is None else str(self.TrackId)
            return f"S{self.SelectionNumber} · {self.ClassName} | {self.Confidence:.2f} (track {track})"
        if self.TrackId is not None:
            return f"{self.ClassName} #{self.TrackId} | {self.Confidence:.2f}"
        return f"{self.ClassName} | {self.Confidence:.2f}"

    @property
    def session_line(self) -> str:
        return f"[f{self.FrameIndex}] " + self.display_line

    def __repr__(self) -> str:  # удобно в логах/тестах
        return (f"Detection({self.ClassName} #{self.TrackId} conf={self.Confidence:.2f} "
                f"{self.X},{self.Y},{self.Width}x{self.Height} f={self.FrameIndex})")


# --------------------------------------------------------------------- FrameData
class ResultObject:
    """Объект из полного списка RESULT: один трек, свой постоянный номер и галочка.

    Как в C#: список ведётся по всему ролику, номер не меняется, а галочка
    означает «показывать на видео и в DETECTIONS только его».
    """

    __slots__ = ("Number", "TrackId", "ClassName", "Confidence", "FrameIndex",
                 "LastFrame", "Frames", "IsChecked", "FramesDetected",
                 "FramesRestored", "FramesOccluded")

    def __init__(self, Number: int = 0, TrackId: Optional[int] = None,
                 ClassName: str = "", Confidence: float = 0.0):
        self.Number = Number
        self.TrackId = TrackId
        self.ClassName = ClassName
        self.Confidence = float(Confidence)
        self.FrameIndex = -1      # первый кадр, где объект замечен
        self.LastFrame = -1
        self.Frames = 0           # в скольких кадрах он есть
        self.IsChecked = False
        self.FramesDetected = 0   # из них с реальной детекцией
        self.FramesRestored = 0   # из них восстановлено по треку
        self.FramesOccluded = 0   # полностью перекрыт (в кадре не виден)

    @property
    def display_line(self) -> str:
        mark = "☑" if self.IsChecked else "☐"
        line = (f"{mark} #{self.Number} {self.ClassName} {self.Confidence:.2f}"
                f" · кадров {self.Frames}")
        if self.FramesRestored:
            line += f" ({self.FramesDetected} дет. + {self.FramesRestored} по треку)"
        return line

    def note_frame(self, frame_index: int, confidence: float) -> None:
        if frame_index is None or frame_index < 0:
            return
        if self.FrameIndex < 0:
            self.FrameIndex = frame_index
        if frame_index != self.LastFrame:
            self.LastFrame = frame_index
            self.Frames += 1
        if confidence > self.Confidence:
            self.Confidence = float(confidence)


class FrameData:
    """Модели/FrameData.cs. Frame — numpy BGR-массив (как cv2 Mat)."""

    __slots__ = ("Frame", "FrameBytes", "FrameIndex", "Timestamp", "Width", "Height",
                 "IsStream", "SourcePath")

    def __init__(self, Frame=None, FrameBytes: Optional[bytes] = None, FrameIndex: int = 0,
                 Timestamp: float = 0.0, Width: int = 0, Height: int = 0,
                 IsStream: bool = False, SourcePath: Optional[str] = None):
        self.Frame = Frame
        self.FrameBytes = FrameBytes
        self.FrameIndex = FrameIndex
        self.Timestamp = Timestamp
        self.Width = Width
        self.Height = Height
        self.IsStream = IsStream
        self.SourcePath = SourcePath


# -------------------------------------------------------------------- SourceItem
class SourceType(Enum):
    Image = 1
    Video = 2


class SourceItem:
    """Модели/SourceItem.cs."""

    __slots__ = ("FilePath", "FileName", "SourceType", "FrameCount", "CurrentFrame",
                 "IsProcessing", "FrameWidth", "FrameHeight")

    def __init__(self, file_path: str, source_type: SourceType):
        import os
        self.FilePath = file_path
        self.FileName = os.path.basename(file_path)
        self.SourceType = source_type
        self.FrameCount = 0
        self.CurrentFrame = 0
        self.IsProcessing = False
        self.FrameWidth = 0
        self.FrameHeight = 0

    @property
    def is_video(self) -> bool:
        return self.SourceType == SourceType.Video

    def __repr__(self) -> str:
        return f"SourceItem({self.FileName}, {self.SourceType.name})"
