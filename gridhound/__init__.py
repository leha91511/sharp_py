"""GridHound (Python) — порт C#/WPF-приложения 33nameless/GridHound.

Детекция (YOLOv5/v8/v11 через ONNX Runtime) + SORT-трекинг (Kalman + венгерский
алгоритм) + ручной выбор объектов с захватом на последующих кадрах + экспорт
(CSV/JSON/кадры/видео).

Публичный API повторяет структуру исходного проекта:
    models, yolo, kalman, hungarian, tracker, selection, edge_geometry, roi,
    timing, preview_coords, auto_correction, export_serial, export_timeline,
    detector, file_source, render, frame_pump, pipeline, controller, gui, cli
"""
__version__ = "1.0.0"

from .models import AppSettings, CocoClasses, Detection, FrameData, SourceItem, SourceType
from .log import LogEntry, LogLevel, LogService

__all__ = [
    "__version__", "AppSettings", "CocoClasses", "Detection", "FrameData", "SourceItem",
    "SourceType", "LogEntry", "LogLevel", "LogService",
]
