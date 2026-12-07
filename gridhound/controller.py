"""Контроллер приложения — порт ViewModels/MainViewModel.cs.

Здесь живёт вся «дирижёрская» логика оригинала: прогон, потребитель инференса,
кэш кадра, публикация списков, ручной выбор, уточнения, экспорт. Отличия от C#
только в идиомах: вместо Dispatcher-а используется ``dispatcher`` (в GUI это
``root.after``), вместо версий-счётчиков — те же счётчики, но проверяемые под
обычными lock-ами. Алгоритмы не менялись.
"""
from __future__ import annotations

import math
import multiprocessing
import os
import queue as queue_module
import tempfile
import threading
import time
from typing import Callable, Dict, List, Optional, Sequence, Set

import cv2
import numpy as np

try:  # превью в JPEG можно показать только через PIL в GUI
    from PIL import Image as _PILImage  # noqa: F401
    _HAS_PIL = True
except Exception:  # noqa: BLE001
    _HAS_PIL = False

from . import borderwalk, contourtrack
from .auto_correction import AutoCorrectionRequests, CorrectionPauseSession
from .appearance import build_appearance
from .detector import DetectorService, find_model, find_seg_model, OnnxRuntimeMissing
from .export_serial import to_csv, to_json
from .export_timeline import SelectionExportTimeline
from .file_source import FileSourceService
from .frame_pump import FramePump
from .hungarian import find_matches
from .log import LogService
from .models import Detection, FrameData, ResultObject, SourceItem, SourceType
from .profiler import PlaybackProfiler
from .pipeline import ExportSettings, export_frames, export_video
from .scanner import (ScanSettings, drop_short_tracks, read_results, rows_to_detections,
                       scan_worker)
from .trackpost import TrackOptions, build_tracks
from .render import HighlightMode, RenderService
from .roi import RoiSchedule
from .selection import SelectionItem, SelectionLogic, SelectionState
from .tracker import TrackerService

MAX_SESSION_ITEMS = 20000  # защита от раздувания памяти на длинном видео


class ApplicationController:
    """Замена MainViewModel: состояние + команды, без привязки к конкретному GUI."""

    def __init__(self, assets_dir: Optional[str] = None, log_service: Optional[LogService] = None):
        self.log = log_service or LogService()
        self.assets_dir = assets_dir or os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "Assets")

        self.file_source = FileSourceService(self.log)
        self.frame_pump = FramePump(self.file_source, self.log)
        self.render_service = RenderService(self.log)
        self.tracker = TrackerService(self.log)
        self.detector: Optional[DetectorService] = None

        # ---- состояние, которое читает GUI ----
        self.images: List[SourceItem] = []
        self.videos: List[SourceItem] = []
        self.selected_source: Optional[SourceItem] = None
        self.preview_png: Optional[bytes] = None
        # Кадр превью «как есть» (BGR, уже с боксами) — GUI масштабирует его сам,
        # без обратного JPEG/PNG-декодирования: это вчетверо дешевле в UI-потоке.
        self.preview_rgb = None
        # Превью рисуется не в полном разрешении источника, а в разумном для экрана:
        # 4K-кадр целиком рисовать/кодировать незачем, на экране он всё равно ~600 px.
        # Количество пикселей исходника (preview_size) при этом остаётся настоящим —
        # клик/зум пересчитываются как раньше.
        self.preview_max_side = 1280
        self.preview_jpeg = _HAS_PIL  # JPEG для превью ~в 15 раз быстрее PNG при том же виде
        self.preview_candidates: List[Detection] = []
        self.preview_size = (0, 0)
        self.detections: List[Detection] = []
        self.session_detections: List[Detection] = []
        self.status_text = "Ready"
        self.resolution = "-"
        self.is_playing = False
        self.current_frame_index = -1
        self.active_tracks_count = 0
        self.timeline_hits: List[int] = []
        self.timeline_frame_count = 0
        self.profile = PlaybackProfiler()
        # ---- RESULT: полный список объектов ролика (как в C#), с номерами и галочками
        self.result_objects: List[ResultObject] = []
        self._result_by_track: Dict[int, ResultObject] = {}
        self._result_next_number = 1
        self._checked_tracks: Set[int] = set()      # галочки RESULT (источник истины)
        self._result_revision = 0                   # меняется, когда список RESULT правился
        self.has_timeline = False
        self.max_frame_seen = 0            # докуда реально дошли (страховка от вранья контейнера)
        self.selection_summary = "Выбор не задан"
        self.tracking_info = "все объекты"
        self.selected_count = 0
        self.export_marks_text = ""
        self.correction_hint = "Для уточнения введи номер S и нажми кнопку"
        self.correction_notice = ""
        self.correction_notice_visible = False
        self.export_inputs_enabled = True
        self.model_status = "модель не загружена"
        self.warning_text = ""            # баннер над превью (нет модели / странный выход)
        self.warning_detail = ""          # готовая команда/подсказка для баннера
        # ---- предварительный поиск объектов («НАЙТИ ОБЪЕКТЫ»), отдельным процессом
        self.scan_state = "idle"          # idle | running | done | cancelled | failed
        self.scan_progress = 0.0          # 0..1
        self.scan_frames_done = 0
        self.scan_total = 0
        self.scan_accuracy = False        # False = «Скорость», True = «Точность»
        self.scan_summary: dict = {}
        self.scan_dets: dict = {}         # кадр -> список Detection из скана
        self.use_scan_results = True      # показывать посчитанное вместо live-детекции
        self._scan_proc = None
        self._scan_queue = None
        self._scan_thread = None
        self._scan_stop = threading.Event()
        self._scan_path = ""
        self._scan_offset = 0
        self.scan_min_frames = 2          # объект должен встретиться хотя бы в стольких
                                          # кадрах, иначе это случайное вхождение (мусор)
        self.scan_garbage = 0             # сколько таких вхождений убрал сборщик мусора
        self.scan_max_coast = 24          # сколько кадров объект живёт «по треку» без
                                          # единой детекции (перекрыт/обрезан краем)
        self.scan_stats: dict = {}        # итоги сборки треков — для лога/статуса
        self._track_stats: dict = {}      # id трека -> TrackInfo (кадры, голоса, медиана)
        self.scan_objects: List[Detection] = []     # все найденные объекты (после скана)
        self.scan_selected_tracks: set = set()      # какие из них показывать/трекать
        self.last_detection_count = 0     # сколько боксов дал последний инференс
        self.drawn_count = 0              # сколько из них реально нарисовано

        # ---- настройки (аналог [ObservableProperty] полей VM) ----
        self.confidence_threshold = 0.45
        self.nms_threshold = 0.45
        self.filter_person_only = False
        self.enable_tracking = True
        self.enable_roi = False
        self.roi_every_frame = False
        self.highlight_mode_index = 0
        self.select_mode = False
        self.active_reacquisition = False
        self.pause_on_correction = True
        self.auto_request_correction = True
        self.exact_frames = False

        # ---- UI-хуки ----
        self.dispatcher: Callable[[Callable[[], None]], None] = lambda fn: fn()
        self.on_preview: Optional[Callable[[], None]] = None
        self.on_detections: Optional[Callable[[], None]] = None
        self.on_state: Optional[Callable[[], None]] = None
        self.on_log: Optional[Callable[[], None]] = None
        self.on_timeline: Optional[Callable[[], None]] = None

        # ---- внутреннее состояние ----
        self._processing = threading.RLock()
        self._cache_lock = threading.Lock()
        self._sel_lock = threading.RLock()
        self._roi_schedule = RoiSchedule()
        self._cached_frame: Optional[np.ndarray] = None
        self._all_current: List[Detection] = []
        self._last_preview_frame_index = -1
        self._last_preview_source_seconds = math.nan
        self._manual_track_anchors: List[Detection] = []
        self._selection: List[SelectionItem] = []
        self._selection_revision = 0
        self._source_version = 0
        self._session_version = 0
        self._tracker_source_version = -1
        self._last_detected_index = -1
        self._last_list_update = 0.0
        self._is_recording = False
        self._is_exporting = False
        self._session_dropped = 0
        self._session_overflow_logged = False
        self._current_source_path: Optional[str] = None
        self._export_timeline = SelectionExportTimeline()
        self._export_marks: set = set()
        self._correction_target = 0
        self._correction_pause = CorrectionPauseSession()
        self._auto_requests = AutoCorrectionRequests()

        # потребитель инференса (Play-режим)
        self._pending: Optional[FrameData] = None
        self._pending_lock = threading.Lock()
        self._det_signal = threading.Event()
        self._det_stop = threading.Event()
        self._det_thread: Optional[threading.Thread] = None

        self.frame_pump.on_frame_ready = self._on_frame_ready
        self.frame_pump.on_playback_finished = self._on_playback_finished
        self.frame_pump.on_error = self._on_pump_error
        self.frame_pump.on_frame_timing = lambda ms: self.profile.add("gap", ms)
        self.log.add_listener(lambda _e: self._notify_log())

        self._init_detector()
        self.log.info("✓ Application initialized")

    # ================================================================= уведомления
    def _notify_log(self) -> None:
        if self.on_log:
            self.dispatcher(self.on_log)

    def _notify_state(self) -> None:
        if self.on_state:
            self.dispatcher(self.on_state)

    # ==================================================================== детектор
    def _init_detector(self) -> None:
        try:
            model_path = find_model(self.assets_dir)
            if model_path is None:
                self.log.warn("Модель не найдена: положите yolov8n.onnx (или yolov5n.onnx) в Assets/")
                self.log.warn("Экспорт: yolo export model=yolov8n.pt format=onnx imgsz=640")
                self.model_status = "модель не загружена"
                self.warning_text = (
                    f"Модель .onnx не найдена в {self.assets_dir}. Положите yolov8n.onnx в "
                    "Assets/ (или укажи файл кнопкой «Модель…»); без модели боксов не будет.")
                self.warning_detail = ("yolo export model=yolov8n.pt format=onnx imgsz=640 "
                                       "-> получившийся yolov8n.onnx положить в Assets/")
                self._notify_state()
                return
            self.log.info(f"Модель: {os.path.basename(model_path)}")
            self.detector = DetectorService(model_path, self.log)
            self.model_status = f"модель: {os.path.basename(model_path)}"
            self.warning_text = ""
            self.warning_detail = ""
            self.apply_highlight_mode()
            self.log.info("✓ GridHound initialized successfully")
        except OnnxRuntimeMissing as ex:
            self.log.error(str(ex))
            self.model_status = "модель не загружена (нет onnxruntime)"
            self.warning_text = str(ex)
            self.warning_detail = ex.command
        except Exception as ex:  # noqa: BLE001
            self.log.error(f"GridHound init failed: {ex}")
            self.model_status = "модель не загружена"
            self.warning_text = f"Не удалось загрузить модель: {ex}"
        self._notify_state()

    def load_model(self, model_path: str) -> bool:
        """Явно загрузить .onnx (кнопка «Модель…» в GUI / --assets в CLI)."""
        try:
            self.detector = DetectorService(model_path, self.log)
            self.assets_dir = os.path.dirname(os.path.abspath(model_path)) or self.assets_dir
            self.model_status = f"модель: {os.path.basename(model_path)}"
            self.warning_text = ""
            self.warning_detail = ""
            self.log.info(f"Модель: {os.path.basename(model_path)}")
            if int(self.highlight_mode_index) != 0 and not self.detector.is_seg_model:
                if self._try_switch_to_seg_model():
                    pass
            self.reanalyse_current_frame()
            self._notify_state()
            return True
        except OnnxRuntimeMissing as ex:
            self.log.error(str(ex))
            self.model_status = "модель не загружена (нет onnxruntime)"
            self.warning_text = str(ex)
            self.warning_detail = ex.command
        except Exception as ex:  # noqa: BLE001
            self.log.error(f"Не удалось загрузить модель: {ex}")
            self.warning_text = f"Не удалось загрузить модель: {ex}"
            self._notify_state()
            return False

    @property
    def highlight_mode(self) -> HighlightMode:
        return HighlightMode(max(0, min(3, int(self.highlight_mode_index))))

    def set_highlight_mode(self, index: int) -> None:
        self.highlight_mode_index = index
        threading.Thread(target=self._apply_highlight_mode_safe, daemon=True).start()

    def _apply_highlight_mode_safe(self) -> None:
        with self._processing:
            self.apply_highlight_mode()

    def apply_highlight_mode(self) -> None:
        """Согласовать режим подсветки с моделью: для контуров нужна seg-модель."""
        if self._is_exporting:
            return
        self._roi_schedule.reset()
        if self.detector is None:
            return
        if self.highlight_mode_index == 0:
            self.detector.BuildMasks = False
            self.refresh_current_frame()
            return
        if not self.detector.is_seg_model and not self._try_switch_to_seg_model():
            self.log.warn("Режим требует seg-модель: положите yolov8n-seg.onnx в Assets/ — "
                          "возвращаю боксы")
            self.highlight_mode_index = 0
            self._notify_state()
            return
        self.detector.BuildMasks = True
        self.reanalyse_current_frame()
        self.log.info("Подсветка: " + ["боксы", "контур", "боксы+контур", "маска+контур"][
            int(self.highlight_mode)])

    def _try_switch_to_seg_model(self) -> bool:
        try:
            seg = find_seg_model(self.assets_dir)
            if seg is None:
                return False
            self.detector = DetectorService(seg, self.log)
            self.log.info(f"Модель: {os.path.basename(seg)} (переключение под сегментацию)")
            return True
        except Exception as ex:  # noqa: BLE001
            self.log.error(f"Не удалось загрузить seg-модель: {ex}")
            return False

    # ===================================================================== источники
    def add_source(self, path: str) -> Optional[SourceItem]:
        if any(s.FilePath == path for s in self.images + self.videos):
            self.log.warn(f"Уже в очереди: {os.path.basename(path)}")
            return None
        if FileSourceService.is_image_file(path):
            item = SourceItem(path, SourceType.Image)
            self.images.append(item)
            self.log.info(f"Added image: {item.FileName}")
        elif FileSourceService.is_video_file(path):
            probe = FileSourceService(self.log)
            try:
                opened = probe.open_video(path)
                if not opened:
                    self.log.error(f"Failed to open video: {path}")
                    return None
                item = SourceItem(path, SourceType.Video)
                item.FrameCount = opened[0]
                item.FrameWidth = int(opened[2])
                item.FrameHeight = int(opened[3])
                self.videos.append(item)
                self.log.info(f"Added video: {item.FileName} ({opened[0]} frames, "
                              f"{opened[1]} fps, {opened[2]}x{opened[3]})")
            finally:
                probe.close()
        else:
            self.log.warn(f"Неподдерживаемый тип файла: {os.path.basename(path)}")
            return None
        self.select_source(item)
        self._notify_state()
        return item

    def remove_source(self, item: Optional[SourceItem]) -> None:
        if item is None:
            return
        for lst in (self.images, self.videos):
            if item in lst:
                lst.remove(item)
        if self.selected_source is item:
            self.selected_source = None
            self._clear_all_for_no_source()
        self.log.info(f"Removed: {item.FileName}")
        self._notify_state()

    def select_source(self, item: Optional[SourceItem]) -> None:
        """Выбор источника сразу показывает его в превью (прогон НЕ стартует)."""
        self.selected_source = item
        if self._is_exporting:
            return
        if item is None:
            self._clear_all_for_no_source()
            self._notify_state()
            return
        if self.frame_pump.is_playing:
            if self._current_source_path == item.FilePath:
                self._notify_state()
                return
            self.stop()
        if self._current_source_path != item.FilePath:
            self._end_selection_correction(False)
            self._source_version += 1
            self._session_version += 1
            self._current_source_path = item.FilePath
            self._session_dropped = 0
            self._session_overflow_logged = False
            self._export_marks.clear()
            self._update_marks_ui()
            with self._sel_lock:
                self._selection.clear()
                self._auto_requests.clear()
                self._export_timeline.clear()
            self.selected_count = 0
            self._update_tracking_info()
            with self._cache_lock:
                self._cached_frame = None
                self._all_current = []
            self.session_detections.clear()
            self._reset_result_objects()
            self.detections.clear()
        # Ползунок кадров должен быть доступен сразу: длину видео знает источник.
        if item.SourceType == SourceType.Video and item.FrameCount > 1:
            self.has_timeline = True
            self.timeline_frame_count = item.FrameCount
            if not self.timeline_hits:
                self.timeline_hits = [0] * min(item.FrameCount, 4096)
            self.current_frame_index = 0
            self._notify_timeline()
        else:
            self.has_timeline = False
            self.timeline_frame_count = 0
        self.frame_pump.show_frame_at(item.FilePath, 0)
        self.status_text = f"Preview: {item.FileName}"
        self.log.info(f"Превью {item.FileName}")
        # «В идеале запускать быстрый поиск при выборе видео»: считаем объекты сразу,
        # чтобы Play только показывал посчитанное.
        if item.SourceType == SourceType.Video:
            self.ensure_fast_search("при выборе видео")
        self._notify_state()

    def _clear_all_for_no_source(self) -> None:
        self._stop_scan()
        self.stop()
        self._source_version += 1
        self._session_version += 1
        self._current_source_path = None
        self._session_dropped = 0
        self._session_overflow_logged = False
        self._export_marks.clear()
        self._update_marks_ui()
        with self._sel_lock:
            self._selection.clear()
            self._auto_requests.clear()
            self._export_timeline.clear()
        with self._cache_lock:
            self._cached_frame = None
            self._all_current = []
        self.preview_png = None
        self.preview_rgb = None
        self.detections.clear()
        self.session_detections.clear()
        self._reset_result_objects()
        self.selected_count = 0
        self._update_tracking_info()

    # ======================================================================= транспорт
    def play(self) -> None:
        if self._is_exporting:
            self.log.warn("Дождись завершения экспорта")
            return
        source = self.selected_source
        if source is None:
            self.log.warn("No source selected")
            return

        self._correction_pause.cancel()  # явный Play забирает транспорт
        self.correction_notice_visible = False
        if self.frame_pump.is_playing:
            if self._current_source_path == source.FilePath:
                if self.frame_pump.is_paused:
                    self.frame_pump.resume()
                    self.is_playing = True
                    self.status_text = f"Playing: {source.FileName}"
                    self._notify_state()
                else:
                    self.log.info("Воспроизведение уже выполняется")
                return
            self.log.info("Переключение источника: останавливаю текущий прогон")
            self.stop()
            self.frame_pump.wait_for_idle(1.0)

        # Новый прогон — не Resume. Инвалидируем очередь UI до вычистки старых воркеров.
        start = max(0, self._last_preview_frame_index)
        rewind = (self.frame_pump.IsVideoSource and
                  start >= self.frame_pump.CurrentVideoFrameCount - 1)
        if rewind:
            start = 0
        self._source_version += 1
        self._session_version += 1
        self._is_recording = False
        self.frame_pump.stop()
        self._stop_det_consumer()
        self.frame_pump.wait_for_idle(2.0)
        self._stop_det_consumer()

        self._source_version += 1
        self._session_version += 1
        self._current_source_path = source.FilePath
        with self._processing:
            self._manual_track_anchors.clear()
            self.tracker.reset()
            self._tracker_source_version = self._source_version
            self._last_detected_index = -1
            self._last_list_update = 0.0
            with self._cache_lock:
                self._all_current = []
                self._cached_frame = None
            with self._sel_lock:
                # Откат — это новый прогон, а не доказательство, что личности выжили.
                if rewind:
                    self._auto_requests.clear()
                    for item in self._selection:
                        SelectionLogic.reset_for_replay(item)
                else:
                    for item in self._selection:
                        SelectionLogic.start_new_tracking_epoch(item, start)
                self.selected_count = len(self._selection)
                self._update_tracking_info()

        self._last_preview_frame_index = start
        self.current_frame_index = start
        self.detections.clear()
        self.preview_png = None
        self.preview_rgb = None
        if rewind:
            self.log.info("Новый прогон с начала: треки сброшены, номера S и подтверждённые "
                          "образцы сохранены")
        self.active_tracks_count = 0
        self.session_detections.clear()
        # RESULT принадлежит ролику и поиску, а не прогону просмотра — не сбрасываем.
        self._session_overflow_logged = False
        self._session_dropped = 0
        self._is_recording = True
        self.timeline_hits = []
        self.has_timeline = False
        self._notify_timeline()
        self.is_playing = True
        self.status_text = f"Playing: {source.FileName}"
        self.log.info("Запись результатов прогона: ON")
        self._notify_state()
        self.frame_pump.ExactFrames = self.exact_frames
        self._ensure_search_before_play(source)
        self.frame_pump.play(source.FilePath, start_frame=start)

    def pause(self) -> None:
        self._correction_pause.cancel()  # явный транспорт пользователя важнее автовозобновления
        self.frame_pump.pause()
        self._show_correction_notice(False)
        self.is_playing = self.frame_pump.is_playing
        self._notify_state()

    def stop(self) -> None:
        if self._correction_target > 0:
            self.correction_hint = "Уточнение отменено: воспроизведение остановлено"
        self._end_selection_correction(False)
        self._source_version += 1
        self._session_version += 1
        self.frame_pump.stop()
        self._stop_det_consumer()
        self._is_recording = False
        self.active_tracks_count = 0
        self.is_playing = False
        self.status_text = "Stopped"
        self._notify_state()

    def shutdown(self) -> None:
        self._stop_scan()
        self.stop()
        self._source_version += 1
        self._session_version += 1
        self.frame_pump.wait_for_idle(2.0)
        with self._cache_lock:
            self._cached_frame = None

    # =================================================================== обработка кадра
    def _on_frame_ready(self, fd: FrameData) -> None:
        if fd is None or fd.Frame is None:
            return
        if self._current_source_path is not None and fd.SourcePath != self._current_source_path:
            return
        if fd.IsStream:
            if not self._cache_frame(fd.Frame, fd.FrameIndex, fd.SourcePath, fd.Timestamp / 1000.0):
                return
            version, session = self._source_version, self._session_version
            self.dispatcher(lambda: self._timeline_guard(version, session, fd.FrameIndex))
            self.refresh_current_frame()
            self._ensure_det_consumer()
            self._submit_to_detector(fd)
            return
        try:
            with self._processing:
                version = self._source_version
                if self._current_source_path is not None and fd.SourcePath != self._current_source_path:
                    return
                recording = self._is_recording
                all_dets = self._detect_frame(fd.Frame, fd.FrameIndex, True, fd.Timestamp / 1000.0)
                if version != self._source_version:
                    return
                if not self._cache_frame(fd.Frame, fd.FrameIndex, fd.SourcePath,
                                         fd.Timestamp / 1000.0):
                    return
                with self._cache_lock:
                    self._all_current = [d.copy() for d in all_dets]
                self.refresh_current_frame()
                self._publish_detections(all_dets, True, recording)
                self.dispatcher(lambda: self._timeline_guard(version, None, fd.FrameIndex))
        except Exception as ex:  # noqa: BLE001
            self.log.error("Frame: " + str(ex))

    def _timeline_guard(self, version: int, session: Optional[int], frame_index: int) -> None:
        if version != self._source_version:
            return
        if session is not None and session != self._session_version:
            return
        self._update_timeline(frame_index)

    def _cache_frame(self, raw, index: int, path: str, source_seconds: float) -> bool:
        with self._cache_lock:
            if self._current_source_path is not None and path != self._current_source_path:
                return False
            self._cached_frame = raw.copy()
            self._last_preview_frame_index = index
            self._last_preview_source_seconds = source_seconds
            return True

    def _detect_frame(self, raw, index: int, track: bool,
                      source_seconds: float = math.nan) -> List[Detection]:
        started = time.perf_counter()
        try:
            return self._detect_frame_timed(raw, index, track, source_seconds)
        finally:
            self.profile.add("detect", (time.perf_counter() - started) * 1000.0)

    def _fill_masks_for_view(self, raw, dets: List[Detection]) -> List[Detection]:
        """Полигоны для просмотра посчитанного кадра («контур»/«маска»).

        Предварительный поиск объектов работает без сегментации (быстрее), так что
        в его результатах есть только боксы — и на экране в режиме контура были
        одни боксы, хотя экспорт масок рисует (он считает всё заново). Здесь один
        проход seg-модели по текущему кадру даёт полигоны, а привязка по IoU
        сохраняет номера треков из скана (по ним работает выбор объектов).
        """
        if self.highlight_mode == HighlightMode.Boxes or not dets:
            return dets
        if self.detector is None or not self.detector.is_seg_model:
            return dets
        if all(d.MaskPolygon for d in dets):
            return dets
        try:
            self.detector.BuildMasks = True
            fresh = self.detector.detect_with_roi(raw, self.confidence_threshold,
                                                  self.nms_threshold, False)
        except Exception as ex:  # noqa: BLE001
            self.log.warn(f"Маски для просмотра не посчитались: {ex}")
            return dets
        for d in dets:
            best, best_iou = None, 0.5
            for f in fresh:
                if f.MaskPolygon is None or f.ClassName != d.ClassName:
                    continue
                iou = SelectionLogic.iou(int(d.X), int(d.Y), int(d.Width), int(d.Height),
                                         int(f.X), int(f.Y), int(f.Width), int(f.Height))
                if iou >= best_iou:
                    best, best_iou = f, iou
            if best is not None:
                d.MaskPolygon = list(best.MaskPolygon)
        return dets

    def _detect_frame_timed(self, raw, index: int, track: bool,
                            source_seconds: float = math.nan) -> List[Detection]:
        if self._tracker_source_version != self._source_version:
            self._manual_track_anchors.clear()
            self.tracker.reset()
            self._roi_schedule.reset()
            self._last_detected_index = -1
            self._tracker_source_version = self._source_version
        is_video = self.frame_pump.IsVideoSource
        temporal = self.enable_tracking and track and is_video
        if not is_video:
            source_seconds = math.nan
        if temporal and math.isfinite(source_seconds):
            # Повторный прогон с начала, перемотка назад, просмотр посчитанного —
            # время источника пошло не вперёд. Трекер (как в C#) такой кадр отбросит,
            # поэтому начинаем новую эпоху вместо пустого превью.
            last = self.tracker._last_time  # noqa: SLF001 - часы трекера, как в порте
            if math.isfinite(last) and source_seconds <= last:
                self.tracker.reset()
                self._last_detected_index = -1
        while self._manual_track_anchors:
            self.tracker.reanchor(self._manual_track_anchors.pop(0))

        low = min(0.10, self.confidence_threshold)  # ContinuationThreshold
        precomputed = self.scan_dets.get(index) if self.use_scan_results else None
        replaying = precomputed is not None
        if precomputed is not None:
            # Кадр уже посчитан отдельным процессом — инференс не нужен.
            dets = [d.copy() for d in precomputed]
            # ...но скан идёт без сегментации, поэтому полигонов в нём нет:
            # в режиме контура/маски дорисовываем их по текущему кадру (только на
            # паузе — во время проигрывания лишний инференс не нужен).
            if not self.frame_pump.is_playing:
                dets = self._fill_masks_for_view(raw, dets)
        elif self._search_only_mode():
            # Поиск уже выполнен или идёт: на лету ничего не считаем, иначе объекты
            # перенумеровывались бы при каждом воспроизведении.
            dets = []
        elif self.detector is None:
            dets = []
        else:
            dets = self.detector.detect_with_roi(
                raw,
                low if temporal else self.confidence_threshold,
                self.nms_threshold,
                self._roi_schedule.due(self.enable_roi, is_video, index, source_seconds,
                                       preview=not track, every_frame=self.roi_every_frame))
        if self.filter_person_only:
            dets = [d for d in dets if d.ClassName == "person"]
        for d in dets:
            d.FrameWidth = raw.shape[1]
            d.FrameHeight = raw.shape[0]
            d.FrameIndex = index
            d.SourceSeconds = source_seconds
            d.Appearance = build_appearance(raw, d)
        if replaying:
            # Просмотр посчитанного: трекер не запускаем — иначе он перенумерует
            # объекты и номера в DETECTIONS перестают совпадать с RESULT.
            track = False
            temporal = False
        if self.enable_tracking and track:
            dets = (self.tracker.update(dets, self.confidence_threshold, low, source_seconds)
                    if temporal else self.tracker.update(dets))
        # Повторный анализ кадра на паузе не должен двигать модель движения.
        if self.enable_tracking and not track:
            with self._cache_lock:
                old = [d.copy() for d in self._all_current]
            costs = [[0.0] * len(old) for _ in range(len(dets))]
            for i, d in enumerate(dets):
                for j, o in enumerate(old):
                    costs[i][j] = (1 - SelectionLogic.iou(d.X, d.Y, d.Width, d.Height,
                                                          o.X, o.Y, o.Width, o.Height)
                                   if d.ClassName == o.ClassName else 10.0)
            for i, j in find_matches(costs, 0.7):
                dets[i].TrackId = old[j].TrackId
        self._apply_selection(dets, track, index, source_seconds)
        self._apply_result_filter(dets)          # галочка в RESULT -> только он
        if track:
            self._last_detected_index = index
        return dets

    def _apply_selection(self, all_dets: List[Detection], advance: bool,
                         observation_frame: int = -1, source_seconds: float = math.nan) -> None:
        with self._sel_lock:
            items = self._selection if advance else [i.clone() for i in self._selection]
            previous = [i.State for i in items]
            SelectionLogic.apply(all_dets, items, self.active_reacquisition, advance,
                                 observation_frame, source_seconds)
            if advance:
                for i, item in enumerate(items):
                    if previous[i] != item.State:
                        self.log.info(item.summary)
                version, revision = self._source_version, self._selection_revision
                summary = "\n".join(i.summary for i in items)
                self.dispatcher(lambda: self._selection_after_apply(version, revision, summary))

    def _selection_after_apply(self, version: int, revision: int, summary: str) -> None:
        if version != self._source_version or revision != self._selection_revision:
            return
        self.selection_summary = summary if summary else "Выбор не задан"
        self._check_automatic_correction()
        self._notify_state()

    # ============================================== RESULT: полный список объектов
    def result_checked_tracks(self) -> Set[int]:
        """Треки, отмеченные галочкой в RESULT (пусто = показываем всё)."""
        return set(self._checked_tracks)

    @property
    def result_filter_active(self) -> bool:
        return bool(self._checked_tracks)

    def result_object_for(self, track_id: Optional[int]) -> Optional[ResultObject]:
        if track_id is None:
            return None
        return self._result_by_track.get(int(track_id))

    def result_number_for(self, detection: Detection) -> Optional[int]:
        """Номер объекта в RESULT — тот же номер показывается в DETECTIONS."""
        obj = self.result_object_for(getattr(detection, "TrackId", None))
        return obj.Number if obj is not None else None

    def result_display_line(self, detection: Detection) -> str:
        """Строка DETECTIONS: номер тот же, что в RESULT (а не номер трека)."""
        number = self.result_number_for(detection)
        note = ""
        if getattr(detection, "IsRestored", False):
            note = " (по треку)"
        if number is None:
            return detection.display_line + note
        return f"#{number} {detection.ClassName} | {detection.Confidence:.2f}{note}"

    def _register_result_object(self, detection: Detection) -> Optional[ResultObject]:
        """Завести/обновить объект в RESULT по номеру трека (номер выдаётся один раз)."""
        track_id = getattr(detection, "TrackId", None)
        if track_id is None:
            return None
        track_id = int(track_id)
        obj = self._result_by_track.get(track_id)
        if obj is None:
            obj = ResultObject(self._result_next_number, track_id,
                               detection.ClassName or "", detection.Confidence)
            self._result_next_number += 1
            self._result_by_track[track_id] = obj
            self.result_objects.append(obj)
            self._result_revision += 1
        before = obj.Frames
        obj.note_frame(detection.FrameIndex, detection.Confidence)
        if obj.Frames != before:
            self._result_revision += 1
        return obj

    def _register_result_objects(self, detections: List[Detection]) -> None:
        for d in detections:
            self._register_result_object(d)

    def _apply_result_filter(self, detections: List[Detection]) -> None:
        """Галочка в RESULT: подсвечиваем/показываем только отмеченные объекты."""
        checked = self.result_checked_tracks()
        for d in detections:
            d.IsSelected = bool(checked) and d.TrackId is not None and int(d.TrackId) in checked
        if checked:
            self.selected_count = sum(1 for d in detections if d.IsSelected)

    def toggle_result_object(self, track_id: Optional[int], on: Optional[bool] = None) -> bool:
        """Галочка в RESULT: включить/снять показ одного объекта."""
        if track_id is None:
            return False
        tid = int(track_id)
        want = (tid not in self._checked_tracks) if on is None else bool(on)
        if want:
            self._checked_tracks.add(tid)
        else:
            self._checked_tracks.discard(tid)
        # фильтр предварительного поиска и список RESULT живут по одним и тем же галочкам
        self.scan_selected_tracks = set(self._checked_tracks)
        obj = self.result_object_for(tid)
        self._result_revision += 1
        if obj is not None:
            obj.IsChecked = want
        elif want:
            obj = self._register_result_object(self._probe_detection(tid))
        number = obj.Number if obj is not None else tid
        self.log.info(("Показываю только #" + str(number) + " " + (obj.ClassName if obj else ""))
                      if want else "Показываю все объекты")
        self.refresh_current_frame()
        self._notify_state()
        return want

    def _probe_detection(self, track_id: int) -> Detection:
        """Заглушка-детекция для трека, о котором известен только номер."""
        probe = Detection(ClassName="", Confidence=0.0, X=0, Y=0, Width=0, Height=0)
        probe.TrackId = int(track_id)
        return probe

    def clear_result_checks(self) -> None:
        """Снять все галочки — снова показывать все объекты."""
        changed = bool(self._checked_tracks) or any(o.IsChecked for o in self.result_objects)
        self._checked_tracks.clear()
        self.scan_selected_tracks.clear()
        for obj in self.result_objects:
            obj.IsChecked = False
        self._result_revision += 1
        if changed:
            self.log.info("Галочки RESULT сняты — показываются все объекты")
            self.refresh_current_frame()
            self._notify_state()

    def jump_to_result_object(self, number: int) -> bool:
        """Перейти к кадру, где объект впервые появился (клик по строке RESULT)."""
        for obj in self.result_objects:
            if obj.Number == number and obj.FrameIndex >= 0:
                self.jump_to_frame(obj.FrameIndex, "RESULT")
                return True
        return False

    def _reset_result_objects(self) -> None:
        """Новый источник/сессия — список RESULT начинается заново."""
        self.result_objects = []
        self._result_by_track = {}
        self._result_next_number = 1
        self._checked_tracks = set()
        self._result_revision += 1

    def _rebuild_result_objects(self) -> None:
        """RESULT после скана: объекты известны целиком — нумеруем по порядку треков."""
        checked = self.result_checked_tracks()
        objects: List[ResultObject] = []
        by_track: Dict[int, ResultObject] = {}
        number = 1
        for d in self.scan_objects:
            if d.TrackId is None:
                continue
            obj = ResultObject(number, int(d.TrackId), d.ClassName or "", d.Confidence)
            stats = self._track_stats.get(int(d.TrackId))
            if stats is not None:
                obj.FrameIndex = stats.first_frame
                obj.LastFrame = stats.last_frame
                obj.Frames = stats.frames_present
                obj.FramesDetected = stats.frames_detected
                obj.FramesRestored = stats.frames_restored
                obj.FramesOccluded = stats.frames_occluded
                if stats.confidence:
                    obj.Confidence = stats.best.Confidence if stats.best else d.Confidence
            else:
                obj.FrameIndex = d.FrameIndex if d.FrameIndex is not None else -1
                obj.LastFrame = obj.FrameIndex
                obj.Frames = sum(1 for rows in self.scan_dets.values()
                                 for row in rows if row.TrackId == d.TrackId)
            obj.IsChecked = int(d.TrackId) in checked
            objects.append(obj)
            by_track[int(d.TrackId)] = obj
            number += 1
        self.result_objects = objects
        self._result_by_track = by_track
        self._result_revision += 1
        self._result_next_number = number
        self._checked_tracks = set(checked)
        self.scan_selected_tracks = set(checked)

    # ==================================================== предварительный поиск
    def _scan_ready_source(self):
        src = self.selected_source
        if src is None or src.SourceType != SourceType.Video:
            return None
        return src

    @property
    def scan_text(self) -> str:
        if self.scan_state == "running":
            total = self.scan_total or 0
            percent = int(round(self.scan_progress * 100))
            return (f"поиск ({'точность' if self.scan_accuracy else 'скорость'}): "
                    f"{self.scan_frames_done}/{total} · {percent}%")
        if self.scan_state == "done":
            frames = len(self.scan_dets)
            objects = self.scan_summary.get("objects", "")
            return (f"посчитано: {frames} кадров"
                    + (f", {objects} объектов" if objects != "" else ""))
        if self.scan_state == "cancelled":
            return f"поиск отменён (готово {len(self.scan_dets)} кадров)"
        if self.scan_state == "failed":
            return "поиск объектов не удался — см. лог"
        return "объекты не искали"

    def _search_only_mode(self) -> bool:
        """Видео с уже сделанным (или идущим) поиском: инференс на лету не нужен."""
        src = self.selected_source
        if not self.use_scan_results or src is None or not getattr(src, "is_video", False):
            return False
        return self.scan_state == "running" or bool(self.scan_dets)

    def has_search_results(self) -> bool:
        return bool(self.scan_dets)

    def ensure_fast_search(self, reason: str = "") -> bool:
        """Быстрый поиск запускается один раз: при выборе видео или первом Play.

        Уже посчитанное (или идущий поиск, в том числе «точный») не трогаем —
        иначе при каждом Play список объектов пересчитывался бы заново.
        """
        src = self.selected_source
        if src is None or not getattr(src, "is_video", False):
            return False
        if self.scan_state == "running" or self.has_search_results():
            return False
        if self.detector is None:
            return False
        if not self.start_scan(accuracy=False):
            return False
        if reason:
            self.log.info(f"Быстрый поиск объектов запущен {reason} "
                          "(на лету при Play больше не считаем)")
        return True

    def _ensure_search_before_play(self, source) -> None:
        """Play сам ничего не ищет: если результатов ещё нет — запускаем быстрый поиск."""
        if getattr(source, "is_video", False):
            self.ensure_fast_search("перед первым просмотром")

    def can_scan(self) -> bool:
        return self._scan_ready_source() is not None and self.detector is not None

    def start_scan(self, accuracy: bool = False) -> bool:
        """«НАЙТИ ОБЪЕКТЫ»: посчитать детекции заранее, в отдельном процессе."""
        src = self._scan_ready_source()
        if src is None:
            self.log.warn("Поиск объектов: выберите видео в SOURCES")
            return False
        if self.detector is None:
            self.log.warn("Поиск объектов: без модели .onnx считать нечем")
            self.warning_text = "Поиск объектов невозможен: модель не загружена"
            self._notify_state()
            return False
        if self.scan_state == "running":
            self.log.warn("Поиск объектов уже идёт")
            return False

        self.scan_accuracy = bool(accuracy)
        with self._cache_lock:
            self.scan_dets.clear()
        self.scan_state = "running"
        self.scan_progress = 0.0
        self.scan_frames_done = 0
        self.scan_total = src.FrameCount or 0
        self.scan_summary = {}
        self.scan_garbage = 0
        self.scan_stats = {}
        self._track_stats = {}
        with self._cache_lock:
            self.scan_objects = []
        self._reset_result_objects()
        self.scan_selected_tracks.clear()
        self._scan_stop.clear()
        self._scan_offset = 0
        self._scan_path = os.path.join(
            tempfile.gettempdir(),
            f"gridhound_scan_{os.getpid()}_{int(time.time())}.jsonl")
        settings = ScanSettings(video_path=src.FilePath,
                                out_path=self._scan_path,
                                model_path=getattr(self.detector, "model_path", ""),
                                accuracy=self.scan_accuracy,
                                confidence=self.confidence_threshold,
                                nms=self.nms_threshold,
                                person_only=self.filter_person_only,
                                workers=int(getattr(self, "scan_workers", 4) or 1),
                                build_masks=bool(getattr(self.detector, "is_seg_model", False)))
        try:
            ctx = multiprocessing.get_context("spawn")
            self._scan_queue = ctx.Queue()
            self._scan_proc = ctx.Process(target=scan_worker,
                                          args=(settings, self._scan_queue, self.assets_dir),
                                          name="gridhound-scan", daemon=True)
            self._scan_proc.start()
        except Exception as ex:  # noqa: BLE001
            self.scan_state = "failed"
            self.log.error(f"Поиск объектов: не удалось запустить процесс: {ex}")
            self._notify_state()
            return False
        self._scan_thread = threading.Thread(target=self._scan_pump,
                                             args=(self._scan_queue,),
                                             name="gridhound-scan-pump", daemon=True)
        self._scan_thread.start()
        mode = "точность (тайлы)" if accuracy else "скорость"
        self.log.info(f"Поиск объектов запущен отдельным процессом: {mode}")
        self.status_text = "Поиск объектов…"
        self._notify_state()
        return True

    def cancel_scan(self) -> None:
        if self.scan_state != "running":
            return
        self._scan_stop.set()
        proc = self._scan_proc
        if proc is not None and proc.is_alive():
            proc.terminate()
        self._scan_ingest()
        self.scan_state = "cancelled"
        self.log.warn(f"Поиск объектов отменён (готово {len(self.scan_dets)} кадров)")
        self._notify_state()

    def _scan_ingest(self) -> None:
        if not self._scan_path:
            return
        try:
            fresh, offset = read_results(self._scan_path, self._scan_offset)
        except OSError as ex:
            self.log.error(f"Поиск объектов: не читается результат: {ex}")
            return
        if not fresh:
            return
        self._scan_offset = offset
        with self._cache_lock:
            for frame, rows in fresh.items():
                dets = rows_to_detections(rows)
                for det in dets:
                    det.FrameIndex = int(frame)
                self.scan_dets[frame] = dets
                # RESULT наполняется здесь, во время поиска, а не во время просмотра.
                # Слабые детекции (< основного порога) объект не создают: они нужны
                # только как опора для продолжения уже подтверждённого трека.
                self._register_result_objects([d for d in dets if not d.IsWeak])
        self.scan_frames_done = len(self.scan_dets)
        total = self.scan_total or self.scan_frames_done
        if total > 0:
            self.scan_progress = min(1.0, self.scan_frames_done / float(total))
        self._notify_state()

    def _scan_pump(self, channel) -> None:
        """Фоновый поток: слушает очередь прогресса и дочитывает файл результатов."""
        last_report = 0.0
        while True:
            message = None
            try:
                message = channel.get(timeout=0.25)
            except queue_module.Empty:
                message = None
            except Exception:  # noqa: BLE001 - очередь закрыта вместе с процессом
                break
            self._scan_ingest()
            if message is not None:
                kind = message[0] if message else ""
                if kind == "progress" and len(message) >= 3:
                    _, done, total = message[:3]
                    self.scan_total = int(total) if total else self.scan_total
                    now = time.monotonic()
                    if now - last_report > 0.4:
                        last_report = now
                        self._notify_state()
                elif kind == "done" and len(message) >= 2:
                    self.scan_summary = dict(message[1] or {})
                    self._scan_ingest()
                    self.scan_state = "done"
                    self.scan_progress = 1.0
                    self.status_text = "Объекты найдены"
                    summary = self.scan_summary
                    self.log.info(
                        f"Поиск объектов завершён: кадров {summary.get('frames', '?')}, "
                        f"объектов {summary.get('objects', '?')}, "
                        f"{summary.get('seconds', '?')} c")
                    self._notify_state()
                    self._consolidate_scan_async()
                    break
                elif kind == "error" and len(message) >= 2:
                    self.scan_state = "failed"
                    self.warning_text = f"Поиск объектов: {message[1]}"
                    self.log.error(f"Поиск объектов: {message[1]}")
                    self._notify_state()
                    break
            proc = self._scan_proc
            if proc is not None and not proc.is_alive() and message is None:
                self._scan_ingest()
                if self.scan_state == "running":
                    # процесс закончился, не прислав «done» (например, его убили)
                    self.scan_state = "done" if self.scan_dets else "failed"
                self._notify_state()
                break
            if self._scan_stop.is_set():
                break

    def _stop_scan(self, keep_results: bool = False) -> None:
        self._scan_stop.set()
        proc = self._scan_proc
        if proc is not None and proc.is_alive():
            proc.terminate()
        self._scan_proc = None
        if not keep_results:
            with self._cache_lock:
                self.scan_dets.clear()
                self.scan_objects = []
            self.scan_selected_tracks.clear()
            self.scan_state = "idle"
            self.scan_progress = 0.0
            self.scan_frames_done = 0
            self.scan_total = 0

    def _consolidate_scan_async(self) -> None:
        if self.scan_state != "done" or not self.scan_dets:
            return
        threading.Thread(target=self._consolidate_scan, name="gridhound-scan-objects",
                         daemon=True).start()

    def track_options(self) -> TrackOptions:
        """Пороги сборки треков (защита от слияния, медиана размера, голосование)."""
        return TrackOptions(confirm_hits=15,
                            min_track_frames=max(2, int(self.scan_min_frames)),
                            max_coast=int(self.scan_max_coast))

    def _consolidate_scan(self) -> None:
        """Собрать объекты из результатов поиска (см. `trackpost`).

        Скан не знает про треки: он просто нашёл объекты в кадрах. Здесь по ним
        собираются устойчивые треки с одним классом на объект, медианой размера и
        непрерывным путём. Сборка ничего не считает нейросетью — это постобработка
        уже посчитанных кадров.
        """
        with self._cache_lock:
            snapshot = {frame: [d.copy() for d in dets]
                        for frame, dets in sorted(self.scan_dets.items())}
        if not snapshot:
            return
        options = self.track_options()
        result = build_tracks(snapshot, options, frame_size=self._frame_size())
        # ложные объекты (разметка, распознанная как лодка или самолёт)
        false_report = self._drop_false_objects(result)
        edge_report = self._extend_scan_edges(result)
        dropped = int(result.dropped)

        with self._cache_lock:
            self.scan_dets = result.dets_by_frame
            self.scan_objects = [t.best.copy() for t in result.tracks if t.best is not None]
            self._track_stats = {t.id: t for t in result.tracks}
        self.scan_garbage = dropped

        if false_report is not None:
            self.log.info(false_report.summary())
        if edge_report is not None and (edge_report.added_total or edge_report.removed_total):
            self.log.info(edge_report.summary())
        restored = sum(t.frames_restored for t in result.tracks)
        occluded = sum(t.frames_occluded for t in result.tracks)
        merges = sum(t.merges for t in result.tracks) // 2
        rejected = sum(t.size_rejects for t in result.tracks)
        duplicates = int(getattr(result, "duplicates", 0))
        edges = ((edge_report.added_total + edge_report.filled_total
                  + edge_report.center_total) if edge_report is not None else 0)
        false_total = len(false_report.phantoms) if false_report is not None else 0
        self.scan_stats = {"tracks": len(result.tracks), "restored": restored,
                           "occluded": occluded, "merges": merges, "size_rejects": rejected,
                           "garbage": dropped, "duplicates": duplicates, "edges": edges,
                           "false_objects": false_total}
        if dropped:
            self.log.info(f"Сборщик мусора: вхождений убрано: {dropped}")
        if duplicates:
            self.log.info(f"Дубли треков: коротких «теней» уверенных объектов убрано: "
                          f"{duplicates}")
        if merges:
            self.log.info(f"Защита от слияния: слипшихся боксов отброшено: {merges}")
        if rejected:
            self.log.info(f"Медиана размера: отклонено скачков размера: {rejected}")
        if restored or occluded:
            self.log.info(f"Путь по треку: восстановлено кадров {restored}, "
                          f"перекрыто {occluded}")
        for info in result.tracks:
            if info.merges or info.size_rejects:
                self.log.info(f"  #{info.id} {info.class_name}: слияний {info.merges}, "
                              f"скачков размера {info.size_rejects}")
        self._rebuild_result_objects()          # полный список с номерами — в RESULT
        self.log.info(f"Найдено объектов: {len(result.tracks)}")
        self.refresh_current_frame()            # кадр мог измениться после сборки
        self._notify_state()

    def _drop_false_objects(self, result):
        """Убрать ложные объекты: то, что модель нашла в разметке или блике.

        Решение принимается не по классу (в ролике может быть настоящий самолёт
        или лодка), а по «второму мнению» быстрого прохода: объект, который то
        же место на полном кадре не подтверждает или подтверждает с провалом
        уверенности, считается ложным. Подробности — `borderwalk.drop_false_tracks`.
        """
        src = self.selected_source
        path = getattr(src, "FilePath", "") if src is not None else ""
        width, height = self._frame_size()
        if not path or not width or not height or not os.path.exists(path):
            return None
        if not getattr(src, "is_video", False):
            return None
        detector = getattr(self, "detector", None)
        if detector is None:
            self.log.info("Проверка ложных объектов: модели нет, пропущена")
            return None
        options = borderwalk.BorderWalkOptions(
            workers=max(1, (os.cpu_count() or 2) // 2))
        try:
            with borderwalk.VideoFrameProvider(path) as provider:
                report = borderwalk.drop_false_tracks(
                    result.dets_by_frame, result.tracks, provider, detector,
                    frame_size=(width, height), options=options, log=self.log)
            return report
        except Exception as exc:                  # проверка не должна ломать поиск
            self.log.info(f"Проверка ложных объектов: пропущена ({exc})")
            return None

    def _extend_scan_edges(self, result):
        """Протянуть контуры объектов на соседние кадры (см. `contourtrack`).

        Детектор теряет объект раньше, чем тот физически уходит из кадра, и
        мигает внутри трека. Контур объекта переносится на соседние кадры
        оптическим потоком и подтягивается к кромкам Кэнни; поиск прекращается
        на первом кадре с настоящей детекцией. После этого — гигиена: треки-
        двойники, кадры под чужим контуром, кадры без контура.
        """
        src = self.selected_source
        path = getattr(src, "FilePath", "") if src is not None else ""
        width, height = self._frame_size()
        if not path or not width or not height or not os.path.exists(path):
            return None
        if not getattr(src, "is_video", False):
            return None
        options = borderwalk.BorderWalkOptions()
        try:
            with borderwalk.VideoFrameProvider(path) as provider:
                report = contourtrack.extend_contours(
                    result.dets_by_frame, result.tracks, provider,
                    frame_size=(width, height),
                    options=contourtrack.ContourOptions(), log=self.log)
                # два трека на одном объекте дают два контура на кадре — убираем
                twins = borderwalk.drop_duplicate_tracks(
                    result.dets_by_frame, result.tracks,
                    options=options, log=self.log)
                # доисканный хвост одного трека не должен ложиться на кадры
                # соседнего трека того же объекта (два контура на одном месте)
                covered = borderwalk.drop_covered_frames(
                    result.dets_by_frame, options=options, log=self.log)
                # кадр без силуэта не рисуем: рамка ни на чём — ошибка
                shapes = borderwalk.fill_restored_polygons(
                    result.dets_by_frame, provider, frame_size=(width, height),
                    options=options, log=self.log)
            report.duplicates = twins.duplicates
            report.covered = covered.removed
            report.shapes = shapes.shapes
            report.removed.update(shapes.removed)
            return report
        except Exception as exc:                  # доискивание не должно ломать поиск
            self.log.info(f"Протягивание контуров: пропущено ({exc})")
            return None

    def _frame_size(self):
        """Размер кадра источника (ширина, высота) — нужен правилам «край кадра»."""
        src = self.selected_source
        if src is not None and getattr(src, "FrameWidth", 0) and getattr(src, "FrameHeight", 0):
            return int(src.FrameWidth), int(src.FrameHeight)
        if self.preview_size[0] and self.preview_size[1]:
            return int(self.preview_size[0]), int(self.preview_size[1])
        for dets in self.scan_dets.values():
            for d in dets:
                if getattr(d, "FrameWidth", 0) and getattr(d, "FrameHeight", 0):
                    return int(d.FrameWidth), int(d.FrameHeight)
        return 0, 0

    def toggle_scan_object(self, track_id: Optional[int], on: Optional[bool] = None) -> bool:
        """Совместимость: отметка найденного объекта = галочка в RESULT."""
        return self.toggle_result_object(track_id, on)

    def scan_selection_text(self) -> str:
        if not self.scan_objects:
            return ""
        chosen = len(self.scan_selected_tracks)
        return (f"найдено объектов: {len(self.scan_objects)}"
                + (f" · выбрано: {chosen}" if chosen else " · показываются все"))

    def scan_frame_count(self) -> int:
        with self._cache_lock:
            return len(self.scan_dets)

    # ==================================================================== превью
    def refresh_current_frame(self) -> None:
        """Перерисовать кэшированный кадр с текущими детекциями (без I/O и инференса)."""
        with self._cache_lock:
            if self._cached_frame is None:
                return
            raw = self._cached_frame.copy()
            all_dets = [d.copy() for d in self._all_current]
        self._apply_selection(all_dets, False)
        self._apply_result_filter(all_dets)
        # Счётчик должен честно показывать и ноль (например, сразу после перемотки,
        # когда кэш детекций уже сброшен, а новый результат ещё не пришёл).
        self.last_detection_count = len(all_dets)
        if all_dets and self.warning_text and self.detector is not None:
            self.warning_text = ""
        selective = self.result_filter_active
        draw = [d for d in all_dets if d.IsSelected] if selective else all_dets
        self.drawn_count = len(draw)
        frame_h, frame_w = raw.shape[:2]
        scale = 1.0
        max_side = int(self.preview_max_side or 0)
        if max_side > 0 and max(frame_w, frame_h) > max_side:
            scale = max_side / float(max(frame_w, frame_h))
        if scale < 0.999:
            warped = cv2.resize(raw, (max(1, int(round(frame_w * scale))),
                                      max(1, int(round(frame_h * scale)))),
                                interpolation=cv2.INTER_AREA)
        else:
            warped, scale = raw, 1.0
        annotated = self.render_service.draw_detections(warped, draw, self.highlight_mode,
                                                        render_scale=scale)
        if self.preview_jpeg:
            ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])
        else:
            ok, buf = cv2.imencode(".png", annotated, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if ok:
            self.preview_png = buf.tobytes()
            self.preview_rgb = annotated   # тот же массив, что закодирован выше
            self.preview_size = (raw.shape[1], raw.shape[0])
            self.preview_candidates = [d.copy() for d in all_dets]
            self.resolution = f"{raw.shape[1]}x{raw.shape[0]}"
        self._publish_detections(all_dets, not self.frame_pump.is_playing or
                                 self.frame_pump.is_paused, False)
        if self.on_preview:
            self.dispatcher(self.on_preview)

    def reanalyse_current_frame(self) -> None:
        if self.detector is None or self._is_exporting:
            return
        version = self._source_version

        def worker():
            with self._processing:
                if version != self._source_version:
                    return
                with self._cache_lock:
                    if self._cached_frame is None:
                        return
                    raw = self._cached_frame.copy()
                    index = self._last_preview_frame_index
                    seconds = self._last_preview_source_seconds
                all_dets = self._detect_frame(raw, index, False, seconds)
                if version != self._source_version:
                    return
                with self._cache_lock:
                    self._all_current = [d.copy() for d in all_dets]
                self.refresh_current_frame()

        threading.Thread(target=worker, daemon=True).start()

    # =============================================================== публикация списков
    def _publish_detections(self, all_dets: List[Detection], force: bool, record: bool) -> None:
        version, session, revision = self._source_version, self._session_version, self._selection_revision
        rows = sorted((d.copy() for d in all_dets),
                      key=lambda d: (d.TrackId if d.TrackId is not None else 10 ** 9, d.X))
        checked = self.result_checked_tracks()
        selective = bool(checked)
        for d in rows:
            d.IsSelected = bool(checked) and d.TrackId is not None and int(d.TrackId) in checked
        count = (sum(1 for d in rows if d.IsSelected) if selective else len(rows)) \
            if self.enable_tracking else 0
        now = time.monotonic()
        update = force or (now - self._last_list_update) >= 0.2
        if update:
            self._last_list_update = now
        recorded = [d.copy() for d in (rows if not selective else [d for d in rows if d.IsSelected])]

        def commit():
            if version != self._source_version or session != self._session_version:
                return
            if revision != self._selection_revision and not update:
                return
            if update:
                # при включённой галочке в DETECTIONS видны только отмеченные
                self.detections = ([d for d in rows if d.IsSelected] if selective else rows)
                self.active_tracks_count = count
                if rows:
                    self._update_timeline(rows[0].FrameIndex)
                if self.on_detections:
                    self.on_detections()
            if record and session == self._session_version:
                for d in recorded:
                    if len(self.session_detections) < MAX_SESSION_ITEMS:
                        self.session_detections.append(d)
                    else:
                        self._session_dropped += 1
                        if not self._session_overflow_logged:
                            self._session_overflow_logged = True
                            self.log.warn(
                                "История просмотра достигла 20000 обнаружений. CSV/JSON будут "
                                "неполными; число пропущенных записей указано в metadata.json. "
                                "Видео/Frames выполняют независимый полный анализ.")
                            self.status_text = "История заполнена: CSV/JSON неполные"
                if self.on_state:
                    self.on_state()

        self.dispatcher(commit)

    # ============================================================ потребитель инференса
    def _ensure_det_consumer(self) -> None:
        if self._det_thread is not None and self._det_thread.is_alive():
            return
        self._det_stop = threading.Event()
        stop = self._det_stop

        def loop():
            while not stop.is_set():
                if not self._det_signal.wait(0.1):
                    continue
                self._det_signal.clear()
                while True:
                    with self._pending_lock:
                        fd, self._pending = self._pending, None
                    if fd is None:
                        break
                    try:
                        self._process_stream_frame(fd, stop)
                    except Exception as ex:  # noqa: BLE001
                        self.log.error("inference: " + str(ex))
                    if stop.is_set():
                        break

        self._det_thread = threading.Thread(target=loop, name="gridhound-inference", daemon=True)
        self._det_thread.start()

    def _submit_to_detector(self, fd: FrameData) -> None:
        with self._pending_lock:
            self._pending = fd  # важен последний кадр; накопленные старые неактуальны
        self._det_signal.set()

    def _process_stream_frame(self, fd: FrameData, stop: threading.Event) -> None:
        with self._processing:
            version = self._source_version
            if (fd.FrameIndex < self._last_detected_index or self.frame_pump.ExactFrames or
                    stop.is_set() or
                    (self._current_source_path is not None and
                     fd.SourcePath != self._current_source_path)):
                return
            recording = self._is_recording
            all_dets = self._detect_frame(fd.Frame, fd.FrameIndex, True, fd.Timestamp / 1000.0)
            if version != self._source_version or stop.is_set():
                return
            with self._cache_lock:
                self._all_current = [d.copy() for d in all_dets]
            self._publish_detections(all_dets, False, recording)
            # На паузе (и после перемотки) следующего кадра не будет — перерисовываем
            # превью сами, иначе кадр остаётся без боксов до первого действия.
            if not self.frame_pump.is_playing or self.frame_pump.is_paused:
                self.refresh_current_frame()

    def _stop_det_consumer(self) -> None:
        try:
            self._det_stop.set()
        except Exception:  # noqa: BLE001
            pass
        with self._pending_lock:
            self._pending = None
        self._det_signal.set()

    def _on_playback_finished(self) -> None:
        # Длину могла уточнить помпа, дочитав файл до конца, — полоса кадров
        # должна укоротиться до реального числа, иначе курсор не доходит до края.
        self._sync_frame_count()
        if self.frame_pump.FinishedCancelled:
            return
        version, session = self._source_version, self._session_version
        recording = self._is_recording
        self._stop_det_consumer()
        thread = self._det_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(5.0)

        def finish():
            with self._processing:
                if version != self._source_version or session != self._session_version:
                    return
                with self._cache_lock:
                    if self._cached_frame is None:
                        return
                    raw = self._cached_frame.copy()
                    index = self._last_preview_frame_index
                    seconds = self._last_preview_source_seconds
                if index != self._last_detected_index:
                    all_dets = self._detect_frame(raw, index, True, seconds)
                    with self._cache_lock:
                        self._all_current = [d.copy() for d in all_dets]
                    self._publish_detections(all_dets, True, recording)
            if version != self._source_version or session != self._session_version:
                return
            self._is_recording = False
            self.is_playing = False
            self.refresh_current_frame()
            self.status_text = "Playback finished"
            self.log.info(f"Результаты сохранены в сессии: {len(self.session_detections)} детекций")
            self._notify_state()

        threading.Thread(target=finish, daemon=True).start()

    def _on_pump_error(self, message: str) -> None:
        self.log.error(message)
        self.is_playing = False
        self._notify_state()

    # ==================================================================== таймлайн
    def _update_timeline(self, frame_index: int) -> None:
        self.current_frame_index = frame_index
        summary = self.profile.take()
        if summary:
            self.log.info(summary)
        if frame_index > self.max_frame_seen:
            self.max_frame_seen = frame_index
        if not self.frame_pump.IsVideoSource:
            return
        count = self.frame_pump.CurrentVideoFrameCount
        if count > 1:
            self.has_timeline = True
            # Уточнённую (меньшую) длину не раздуваем обратно контейнерной оценкой.
            if self.timeline_frame_count <= 0 or count <= self.timeline_frame_count:
                self.timeline_frame_count = count
        if frame_index < 0:
            return
        if self._is_recording:
            if frame_index >= len(self.timeline_hits):
                new_len = max(64, max(len(self.timeline_hits) * 2, frame_index + 1))
                self.timeline_hits.extend([0] * (new_len - len(self.timeline_hits)))
            self.timeline_hits[frame_index] += 1
            self._notify_timeline()

    def _sync_frame_count(self) -> None:
        count = int(self.frame_pump.CurrentVideoFrameCount or 0)
        if count > 1 and (self.timeline_frame_count <= 0 or count < self.timeline_frame_count):
            self.timeline_frame_count = count
            if len(self.timeline_hits) > count:
                del self.timeline_hits[count:]
            self._notify_timeline()

    def _notify_timeline(self) -> None:
        if self.on_timeline:
            self.dispatcher(self.on_timeline)

    def jump_to_timeline_frame(self, frame_index: int) -> None:
        self.jump_to_frame(frame_index, "TIMELINE")

    def _reset_tracking_epoch(self) -> None:
        """Переход по таймлайну — новое начало отсчёта для трекера.

        В C# (и в переносе как есть) `TrackerService.Update` отбрасывает кадр, если
        время источника не больше предыдущего: `sourceSeconds <= _lastTime → return []`.
        После перемотки НАЗАД это оставляло пустое превью и «замороженные» боксы до тех
        пор, пока время снова не обгонит старое. Сбрасываем трекер (у него Reset как раз
        чистит и часы) и разрешаем детекцию на новом кадре.
        """
        with self._processing:
            self.tracker.reset()
            self._last_detected_index = -1

    def seek_to_frame(self, frame_index: int, resume: bool = False) -> None:
        """Перемотка (ползунок кадров): показать кадр, при желании — продолжить прогон с него."""
        src = self.selected_source
        if src is None:
            return
        if self.frame_pump.is_playing:
            self.stop()
        self._reset_tracking_epoch()
        self._last_preview_frame_index = int(frame_index)
        self.current_frame_index = int(frame_index)
        self.frame_pump.show_frame_at(src.FilePath, int(frame_index))
        self._notify_timeline()
        if resume:
            self.play()

    def jump_to_frame(self, frame_index: int, reason: str = "") -> None:
        src = self.selected_source
        if src is None:
            self.log.warn("Источник не выбран — перейти к кадру нельзя")
            return
        if self.frame_pump.is_playing:
            self.stop()
        self._reset_tracking_epoch()
        self.frame_pump.show_frame_at(src.FilePath, frame_index)
        self.log.info(f"Переход к кадру {frame_index} ({reason})")

    # ================================================================ ручной выбор
    def select_at(self, frame_x: float, frame_y: float, additive: bool = False) -> None:
        """Клик по превью: координаты в пикселях кадра."""
        if not self.select_mode or self._is_exporting:
            return
        self._selection_revision += 1
        snap = [d.copy() for d in self.preview_candidates]
        with self._sel_lock:
            hit = SelectionLogic.hit_test(snap, frame_x, frame_y)
            if self._correction_target > 0:
                if hit >= 0:
                    self._correct_selection(snap[hit])
                else:
                    self.correction_hint = ("В этой точке нет обнаружения; попробуй другой кадр "
                                            "или снизь порог")
                self.refresh_current_frame()
                return
            if hit < 0:
                if not additive:
                    self._selection.clear()
                count = len(self._selection)
            else:
                count = SelectionLogic.toggle(self._selection, snap[hit], additive)
            frame = snap[hit].FrameIndex if hit >= 0 else (
                snap[0].FrameIndex if snap else self._last_preview_frame_index)
            self._record_selection_action(frame)
            self.selected_count = count
            self._update_tracking_info()
            self.log.info(f"Выбор: следим за {count} объект(ами) — подсвечиваем и треким только их"
                          if count > 0 else "Выбор: снят — рисуем все объекты")
        self.refresh_current_frame()
        self._notify_state()

    def set_selection_for(self, d: Optional[Detection], on: bool) -> None:
        """Чекбокс «следить» в списке DETECTIONS."""
        if d is None or self._is_exporting:
            return
        self._selection_revision += 1
        with self._sel_lock:
            if on and self._correction_target > 0:
                self._correct_selection(d)
                self.refresh_current_frame()
                return
            changed = SelectionLogic.set_selection(self._selection, d, on)
            if changed:
                self._record_selection_action(d.FrameIndex)
            self.selected_count = len(self._selection)
            self._update_tracking_info()
        if changed:
            name = f"{d.ClassName} #{d.TrackId}" if (d.TrackId or 0) > 0 else d.ClassName
            self.log.info(f"Выбор: «{name}» — трекинг включён" if on
                          else f"Выбор: {d.ClassName} — трекинг выключен")
        self.refresh_current_frame()
        self._notify_state()

    def clear_selection(self) -> None:
        if self._is_exporting:
            return
        self._selection_revision += 1
        with self._sel_lock:
            had = len(self._selection) > 0
            self._selection.clear()
            self._auto_requests.clear()
            self._record_selection_action(
                self.preview_candidates[0].FrameIndex if self.preview_candidates
                else self._last_preview_frame_index)
        self.selected_count = 0
        self._update_tracking_info()
        if had:
            self.log.info("Выбор: снят — рисуем все объекты")
        self.refresh_current_frame()
        self._notify_state()

    def _record_selection_action(self, frame: int) -> None:
        with self._sel_lock:
            self._export_timeline.record(frame, self._selection)

    def _update_tracking_info(self) -> None:
        with self._sel_lock:
            self.tracking_info = f"выбрано: {len(self._selection)}" if self._selection else "все объекты"
            self.selection_summary = ("\n".join(i.summary for i in self._selection)
                                      if self._selection else "Выбор не задан")
            if not self._selection:
                self._end_selection_correction(True)

    # ================================================================ уточнения
    def _show_correction_notice(self, resumes_automatically: bool) -> None:
        self.correction_notice_visible = self._correction_target > 0 and self.frame_pump.is_paused
        if self._correction_target <= 0:
            self.correction_notice = ""
            return
        head = f"Уточнение S{self._correction_target} · видео на паузе"
        tail = ("Нажми на нужный обнаруженный объект в превью — видео продолжится. Если объекта "
                "нет, выбери «Продолжить без уточнения»." if resumes_automatically else
                "Нажми на нужный обнаруженный объект в превью, чтобы подтвердить выбор. Видео "
                "останется на паузе; для продолжения нажми Play.")
        self.correction_notice = head + " — " + tail

    def arm_selection_correction(self, number_text: str) -> None:
        if self._is_exporting:
            return
        if self._correction_target > 0:
            self._end_selection_correction(True)
            self.correction_hint = "Уточнение отменено"
            self._notify_state()
            return
        text = (number_text or "").strip().lstrip("Ss")
        try:
            number = int(text)
        except ValueError:
            self.correction_hint = "Введи номер, например 1 или S1"
            self._notify_state()
            return
        with self._sel_lock:
            if not any(i.Number == number for i in self._selection):
                self.correction_hint = "Такого номера выбора нет"
                self._notify_state()
                return
        self._correction_target = number
        self.select_mode = True
        auto_paused = self._correction_pause.begin(
            self.pause_on_correction, self.frame_pump.IsVideoSource,
            self.frame_pump.is_playing, self.frame_pump.is_paused,
            self._session_version, self._current_source_path or "")
        if auto_paused:
            self.frame_pump.set_paused(True)
            self.status_text = "Paused: уточнение объекта"
        self._show_correction_notice(auto_paused)
        self.correction_hint = (f"S{number}: кликни нужный объект в превью "
                                f"(повтор кнопки — отмена)")
        self._notify_state()

    def _correct_selection(self, d: Detection) -> bool:
        if self._correction_target <= 0:
            return False
        with self._sel_lock:
            item = next((i for i in self._selection if i.Number == self._correction_target), None)
            if item is None:
                self._end_selection_correction(True)
                return False
            if any(i is not item and SelectionLogic.same_item(d, i) for i in self._selection):
                self.correction_hint = "Этот объект уже связан с другим номером"
                return True
            SelectionLogic.rebind(item, d)
            self._record_selection_action(d.FrameIndex)
            self._manual_track_anchors.append(d.copy())
            for other in self.preview_candidates:
                if (other.TrackId is not None and other.TrackId != item.LastTrackId and
                        other.ClassName == d.ClassName and
                        SelectionLogic.iou(other.X, other.Y, other.Width, other.Height,
                                           d.X, d.Y, d.Width, d.Height) < .05):
                    item.KnownOtherIds.add(other.TrackId)
            self.log.info(f"S{item.Number}: пользователь уточнил объект")
            self._end_selection_correction(True)
            self.correction_hint = (f"S{item.Number}: клик принят, кадр {d.FrameIndex}. "
                                    f"Проверяю следующие наблюдения.")
            self._update_tracking_info()
        return True

    def cancel_selection_correction(self) -> None:
        if self._correction_target <= 0:
            return
        self._end_selection_correction(True)
        self.correction_hint = "Уточнение отменено"
        self._notify_state()

    def continue_without_correction(self) -> None:
        if self._correction_target <= 0:
            return
        self._end_selection_correction(True)
        self.correction_hint = ("Продолжаю без уточнения. Повторного запроса для этой потери "
                                "не будет.")
        self._notify_state()

    def _end_selection_correction(self, restore_playback: bool) -> None:
        with self._sel_lock:
            target = next((i for i in self._selection
                           if i.Number == self._correction_target), None)
            if target is not None:
                self._auto_requests.suppress(target.Key)
        self._correction_target = 0
        self.correction_notice_visible = False
        resume = restore_playback and self._correction_pause.finish(
            self.frame_pump.is_playing, self.frame_pump.is_paused,
            self._session_version, self._current_source_path or "")
        if not restore_playback:
            self._correction_pause.cancel()
        if resume:
            self.frame_pump.resume()
            self.is_playing = True
            name = os.path.basename(self._current_source_path or "")
            self.status_text = f"Playing: {name}"

    def _check_automatic_correction(self) -> None:
        if (not self.auto_request_correction or self._correction_target > 0 or self._is_exporting or
                not self.frame_pump.IsVideoSource or not self.frame_pump.is_playing or
                self.frame_pump.is_paused):
            return
        number = 0
        with self._sel_lock:
            for item in self._selection:
                if self._auto_requests.observe(
                        item.Key, item.State == SelectionState.Tracked,
                        item.LastObservedClock, item.LastConfirmedClock):
                    number = item.Number
                    break
        if number == 0:
            return
        self.arm_selection_correction(str(number))
        if self._correction_target > 0:
            self.correction_hint = (f"S{number}: не удалось уверенно восстановить объект. Укажи "
                                    f"его или продолжи без уточнения.")

    # ================================================================ отметки кадров
    def mark_current_frame(self) -> None:
        if self.current_frame_index < 0:
            self.log.warn("Нет текущего кадра — сначала откройте источник")
            return
        if self.current_frame_index in self._export_marks:
            self._export_marks.discard(self.current_frame_index)
        else:
            self._export_marks.add(self.current_frame_index)
        self._update_marks_ui()
        self._notify_state()

    def clear_export_marks(self) -> None:
        self._export_marks.clear()
        self._update_marks_ui()
        self._notify_state()

    def _update_marks_ui(self) -> None:
        marks = sorted(self._export_marks)
        if not marks:
            self.export_marks_text = ""
        else:
            head = ", ".join(str(m) for m in marks[:10]) + (" …" if len(marks) > 10 else "")
            self.export_marks_text = f"marked {len(marks)}: {head}"
        self.log.info("Отметки кадров сняты — экспорт будет по всем кадрам с детекциями"
                      if not marks else
                      f"Кадр {self.current_frame_index}: всего отмечено {len(marks)} — "
                      f"экспорт сохранит только их")

    # ====================================================================== экспорт
    def _capture_export_settings(self) -> ExportSettings:
        if int(self.highlight_mode) != 0 and (self.detector is None or
                                              not self.detector.is_seg_model):
            raise RuntimeError("Режим контура/маски ещё не применён: дождись загрузки "
                               "seg-модели или выбери боксы и повтори экспорт.")
        with self._sel_lock:
            replay = self._export_timeline.snapshot()
        return ExportSettings(
            tracking=self.enable_tracking,
            person_only=self.filter_person_only,
            confidence=self.confidence_threshold,
            low=min(0.10, self.confidence_threshold),
            nms=self.nms_threshold,
            active=self.active_reacquisition,
            highlight=self.highlight_mode,
            roi=self.enable_roi,
            roi_every_frame=self.roi_every_frame,
            selection=replay,
        )

    def export_snapshot(self) -> List[Detection]:
        """Наблюдения просмотра для CSV/JSON (с учётом истории выбора)."""
        with self._sel_lock:
            selective = self._export_timeline.has_history
        data = self.session_detections if self.session_detections else self.detections
        rows = [d.copy() for d in data if (d.IsSelected or not selective)]
        rows.sort(key=lambda d: (d.FrameIndex,
                                 d.SelectionNumber if d.SelectionNumber is not None else 0))
        return rows

    def export_csv(self, path: str) -> int:
        data = self.export_snapshot()
        if not data:
            self.log.warn("Экспорт: нечего сохранять (прогон ещё не выполнен)")
            return 0
        with open(path, "w", encoding="utf-8-sig", newline="") as fh:
            fh.write(to_csv(data))
        self._write_observation_metadata(path, len(data), self._session_dropped)
        self.log.info(f"CSV сохранён: {path} ({len(data)} записей)")
        return len(data)

    def export_json(self, path: str) -> int:
        data = self.export_snapshot()
        if not data:
            self.log.warn("Экспорт: нечего сохранять (прогон ещё не выполнен)")
            return 0
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(to_json(data))
        self._write_observation_metadata(path, len(data), self._session_dropped)
        self.log.info(f"JSON сохранён: {path} ({len(data)} записей)")
        return len(data)

    def _write_observation_metadata(self, path: str, count: int, dropped: int) -> None:
        import json
        payload = {
            "analysis_mode": "view_observations",
            "source": self._current_source_path or "",
            "records": count,
            "history_truncated": dropped > 0,
            "dropped_records": dropped,
            "note": ("Observed processing frames only; not identical to full video/Frames "
                     "reanalysis. time/source_seconds refer to source; observed_at is "
                     "processing wall clock."),
        }
        with open(path + ".metadata.json", "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
        if dropped > 0:
            self.log.warn(f"История неполная: не сохранено обнаружений {dropped}. "
                          f"Подробности в {path}.metadata.json")

    def _export_detections(self):
        """Что рисовать на сохранении: найденные поиском объекты, если они есть.

        Иначе экспорт заново гонял модель и терял всё, что доискано по рёбрам:
        в предпросмотре докатки видны, а в файле — нет. Теперь при готовом поиске
        сохраняется ровно то, что видно в предпросмотре.
        """
        if not self.use_scan_results or not self.scan_dets:
            return None
        if self.scan_state != "done":
            return None
        with self._cache_lock:
            snapshot = {int(f): [d.copy() for d in dets]
                        for f, dets in self.scan_dets.items() if dets}
        if not snapshot:
            return None
        edge = sum(1 for dets in snapshot.values() for d in dets
                   if getattr(d, "IsEdgeContinuation", False))
        self.log.info(f"Сохранение: рисую результаты поиска ({len(snapshot)} кадров), "
                      f"в том числе доисканных по рёбрам: {edge}")
        return snapshot

    def export_frames(self, folder: str,
                      progress: Optional[Callable[[int, int, int], None]] = None) -> int:
        src = self.selected_source
        if src is None:
            self.log.warn("Экспорт кадров: источник не выбран")
            return 0
        imported = self._export_detections()
        if self.detector is None and imported is None:
            self.log.error("Экспорт: модель не загружена")
            return 0
        if self._is_exporting:
            self.log.warn("Экспорт уже выполняется")
            return 0
        if imported is not None:
            self.log.info("Frames: рисую найденные объекты (как в предпросмотре), "
                          "без повторного инференса")
        self._is_exporting = True
        self.export_inputs_enabled = False
        self._notify_state()
        try:
            if self.frame_pump.is_playing:
                self.log.info("Останавливаю воспроизведение ради экспорта")
                self.stop()
                self.frame_pump.wait_for_idle(2.0)
            os.makedirs(folder, exist_ok=True)
            settings = self._capture_export_settings()
            self.log.info("Frames: полный повторный анализ, не копия наблюдений просмотра; "
                          "история выбора применяется по исходным кадрам.")
            marks = sorted(self._export_marks)
            self.log.info(f"Экспорт кадров начат: {'выборочно ' + str(len(marks)) + ' шт' if marks else 'все кадры с детекциями'}…")
            saved = export_frames(src.FilePath, folder, self.detector, self.render_service,
                                  settings, marks, self.log,
                                  progress=progress, imported=imported)
            self.log.info(f"✓ Кадры сохранены: {saved} шт. в {folder}")
            self.status_text = f"export done: {saved} files"
            return saved
        except Exception as ex:  # noqa: BLE001
            self.log.error(f"Ошибка экспорта кадров: {ex}")
            self.status_text = "export failed"
            return 0
        finally:
            self._is_exporting = False
            self.export_inputs_enabled = True
            threading.Thread(target=self._apply_highlight_mode_safe, daemon=True).start()
            self._notify_state()

    def export_video(self, out_path: str,
                     progress: Optional[Callable[[int, int], None]] = None) -> int:
        src = self.selected_source
        if src is None:
            self.log.warn("Экспорт видео: источник не выбран")
            return 0
        imported = self._export_detections()
        if self.detector is None and imported is None:
            self.log.error("Экспорт видео: модель не загружена")
            return 0
        if self._is_exporting:
            self.log.warn("Экспорт уже выполняется")
            return 0
        if FileSourceService.is_image_file(src.FilePath):
            self.log.warn("Экспорт видео: выбранное изображение — возьмите «Frames»")
            return 0
        if imported is not None:
            self.log.info("Видео: рисую найденные объекты (как в предпросмотре), "
                          "без повторного инференса")
        self._is_exporting = True
        self.export_inputs_enabled = False
        self._notify_state()
        try:
            if self.frame_pump.is_playing:
                self.log.info("Останавливаю воспроизведение ради экспорта видео")
                self.stop()
                self.frame_pump.wait_for_idle(2.0)
            settings = self._capture_export_settings()
            self.log.info("Экспорт видео начат… (режим подсветки: " + [
                "боксы", "контур", "боксы+контур", "маска+контур"][int(self.highlight_mode)] + ")")
            if imported is None:
                self.log.info("Видео: полный повторный анализ с начала исходника, история "
                              "выбора по кадрам; без звука. CSV/JSON — отдельные наблюдения.")
            else:
                self.log.info("Видео: результаты поиска (с рёберными докатками краёв и "
                              "провалов), история выбора по кадрам; без звука.")
            written = export_video(src.FilePath, out_path, self.detector,
                                   self.render_service, settings, self.log,
                                   progress=progress, imported=imported)
            self.log.info(f"✓ Видео сохранено: {written} кадров → {out_path}"
                          if written else "Экспорт видео не выполнен (см. сообщения выше)")
            self.status_text = (f"video export done: {written} frames" if written
                                else "video export failed")
            return written
        except Exception as ex:  # noqa: BLE001
            self.log.error(f"Ошибка экспорта видео: {ex}")
            self.status_text = "video export failed"
            return 0
        finally:
            self._is_exporting = False
            self.export_inputs_enabled = True
            threading.Thread(target=self._apply_highlight_mode_safe, daemon=True).start()
            self._notify_state()

    # ================================================================== настройки
    def set_confidence(self, value: float) -> None:
        self.confidence_threshold = float(value)
        self.reanalyse_current_frame()

    def set_nms(self, value: float) -> None:
        self.nms_threshold = float(value)
        self.reanalyse_current_frame()

    def set_person_only(self, value: bool) -> None:
        self.filter_person_only = bool(value)
        self.reanalyse_current_frame()

    def set_tracking(self, value: bool) -> None:
        self.enable_tracking = bool(value)
        self.reanalyse_current_frame()

    def set_roi(self, value: bool) -> None:
        self.enable_roi = bool(value)
        with self._processing:
            self._roi_schedule.reset()
        self.log.info("ROI включён: центральный верхний участок 36%x44%. Экономный — раз в 0,2 с "
                      "исходника; каждый кадр — существенно тяжелее." if value
                      else "ROI выключен: только полный кадр.")
        self.reanalyse_current_frame()

    def set_roi_every_frame(self, value: bool) -> None:
        self.roi_every_frame = bool(value)
        with self._processing:
            self._roi_schedule.reset()
        self.log.info("Частота ROI: каждый обработанный кадр, до двух запусков модели на кадр."
                      if value else
                      "Частота ROI: экономный, не чаще раза в 0,2 с исходника.")
        self.reanalyse_current_frame()

    def set_exact_frames(self, value: bool) -> None:
        self.exact_frames = bool(value)
        self.frame_pump.ExactFrames = self.exact_frames
