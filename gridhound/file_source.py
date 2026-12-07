"""Источник файлов (видео/картинки) — порт Services/FileSourceService.cs (OpenCV)."""
from __future__ import annotations

import os
import threading
from typing import Optional, Tuple

import cv2
import numpy as np

from .log import LogService
from .models import FrameData
from .timing import SourceTiming

VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tiff")


class FileSourceService:
    def __init__(self, log_service: Optional[LogService] = None):
        self._log = log_service
        self._timing = SourceTiming()
        # FFmpeg-бэкенд OpenCV не безопасен при одновременном чтении и перемотке
        # из разных потоков (падал с async_lock). Сериализуем доступ к захвату.
        self._lock = threading.RLock()
        # Реальное число кадров, уточнённое по факту дочитывания до конца файла:
        # контейнер для VFR-файлов завышает его на 15-20 %.
        self._real_counts: dict = {}
        self._capture: Optional[cv2.VideoCapture] = None
        self._current_frame: Optional[np.ndarray] = None
        self.ExactFps: float = 25.0

    # ------------------------------------------------------------------ типы
    @staticmethod
    def is_video_file(path: str) -> bool:
        return os.path.splitext(path)[1].lower() in VIDEO_EXTS

    @staticmethod
    def is_image_file(path: str) -> bool:
        return os.path.splitext(path)[1].lower() in IMAGE_EXTS

    # ------------------------------------------------------------------ видео
    def open_video(self, path: str) -> Optional[Tuple[int, float, int, int]]:
        """Открыть видео. Возвращает (frame_count, fps, width, height) или None."""
        try:
            self.close()
            self._capture = cv2.VideoCapture(path)
            self._timing.reset()
            if not self._capture.isOpened():
                self._error(f"Failed to open video: {path}")
                self._capture = None
                return None
            reported_frames = int(self._capture.get(cv2.CAP_PROP_FRAME_COUNT))
            frame_count = self._probe_frame_count(path) or reported_frames
            measured = self._real_counts.get(path, 0)
            if measured > 0 and (frame_count <= 0 or measured < frame_count):
                frame_count = measured   # контейнер завышал — берём измеренное
            if reported_frames and frame_count and frame_count != reported_frames and self._log:
                self._log.warn(f"Контейнер сообщает {reported_frames} кадров, реально {frame_count} — "
                               "ориентируюсь на реальное число")
            reported_fps = float(self._capture.get(cv2.CAP_PROP_FPS))
            self.ExactFps = reported_fps if (reported_fps and np.isfinite(reported_fps)
                                             and reported_fps > 0) else 25.0
            fps = max(1, int(self.ExactFps))  # legacy API воспроизведения
            width = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if self._log:
                self._log.info(f"Video opened: {os.path.basename(path)} "
                               f"({width}x{height}, {frame_count} frames, {fps} fps)")
            return frame_count, fps, width, height
        except Exception as ex:  # noqa: BLE001
            self._error(f"Exception opening video: {ex}")
            return None

    OpenVideo = open_video

    def note_real_frame_count(self, path: str, count: int) -> None:
        """Запомнить реальную длину файла, дочитанного до конца."""
        if path and count > 0:
            known = self._real_counts.get(path, 0)
            self._real_counts[path] = min(known, count) if known else count

    NoteRealFrameCount = note_real_frame_count

    def _probe_frame_count(self, path: str = "") -> int:
        """Реальное число кадров: перемотка в конец + POS_FRAMES.

        `CAP_PROP_FRAME_COUNT` часто оценивается по длительности контейнера и для
        VFR/обрезанных файлов завышается на 15–20 %. Из-за этого ползунок кадров
        не доходил до правого края, а перемотка упиралась в несуществующие кадры.
        """
        if not path:
            return 0
        probe = None
        try:
            probe = cv2.VideoCapture(path)   # отдельный захват: основной не трогаем
            if not probe.isOpened():
                return 0
            probe.set(cv2.CAP_PROP_POS_AVI_RATIO, 1.0)
            count = int(probe.get(cv2.CAP_PROP_POS_FRAMES))
            return count if count > 0 else 0
        except Exception:  # noqa: BLE001
            return 0
        finally:
            if probe is not None:
                probe.release()

    def read_next_frame(self, raw_only: bool = False) -> Optional[FrameData]:
        with self._lock:
            return self._read_next_frame_unlocked(raw_only)

    def _read_next_frame_unlocked(self, raw_only: bool = False) -> Optional[FrameData]:
        if self._capture is None or not self._capture.isOpened():
            return None
        ok, frame = self._capture.read()
        if not ok or frame is None or frame.size == 0:
            return None
        frame_index = int(self._capture.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        timestamp = self._timing.resolve_milliseconds(
            frame_index,
            float(self._capture.get(cv2.CAP_PROP_POS_MSEC)),
            float(self._capture.get(cv2.CAP_PROP_FPS)))
        return self._create_frame_data(frame, frame_index, timestamp, encode_bytes=not raw_only)

    ReadNextFrame = read_next_frame

    def seek_frame(self, frame_index: int) -> bool:
        with self._lock:
            if self._capture is None or not self._capture.isOpened():
                return False
            try:
                self._capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                return True
            except Exception:  # noqa: BLE001
                return False

    SeekFrame = seek_frame

    # --------------------------------------------------------------- картинки
    def open_image(self, path: str) -> Optional[Tuple[int, int]]:
        try:
            data = np.fromfile(path, dtype=np.uint8)  # корректно для не-ASCII путей
            self._current_frame = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
            if self._current_frame is None or self._current_frame.size == 0:
                self._error(f"Failed to open image: {path}")
                return None
            height, width = self._current_frame.shape[:2]
            if self._log:
                self._log.info(f"Image opened: {os.path.basename(path)} ({width}x{height})")
            return width, height
        except Exception as ex:  # noqa: BLE001
            self._error(f"Exception opening image: {ex}")
            return None

    OpenImage = open_image

    def get_current_image_frame(self) -> Optional[FrameData]:
        if self._current_frame is None or self._current_frame.size == 0:
            return None
        return self._create_frame_data(self._current_frame, 0, 0.0)

    GetCurrentImageFrame = get_current_image_frame

    def close(self) -> None:
        with self._lock:
            if self._capture is not None:
                self._capture.release()
            self._capture = None
            self._current_frame = None

    Close = close

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _create_frame_data(frame: np.ndarray, frame_index: int, timestamp: float,
                           encode_bytes: bool = True) -> FrameData:
        # frame — BGR (нативный порядок каналов OpenCV) и остаётся BGR.
        # PNG на каждый кадр прогона стоил 10-30 мс — для стрима не кодируем вовсе.
        image_bytes = None
        if encode_bytes:
            ok, buf = cv2.imencode(".png", frame)
            image_bytes = buf.tobytes() if ok else None
        height, width = frame.shape[:2]
        return FrameData(Frame=frame.copy(), FrameBytes=image_bytes, FrameIndex=frame_index,
                         Timestamp=timestamp, Width=width, Height=height)

    def _error(self, message: str) -> None:
        if self._log:
            self._log.error(message)
