"""Помпа кадров — порт Services/FramePump.cs (C# Task/Thread -> Python threading).

Ключевые свойства оригинала сохранены:
 - кадры идут в темпе FPS, пауза не «съедает» кадры и не переоткрывает источник;
 - Stop() не блокирует вызывающий (UI) поток;
 - wait_for_idle() дожидается и текущего прогона, и уже начавшегося обработчика кадра;
 - повторный play() на том же прогоне = снятие паузы;
 - ShowFrameAt() для перехода из списка результатов (переоткрытие + seek).
"""
from __future__ import annotations

import os
import threading
import time
from typing import Callable, Optional

from .file_source import FileSourceService
from .log import LogService
from .models import FrameData


class FramePump:
    def __init__(self, file_source: FileSourceService, log_service: Optional[LogService] = None):
        self._file_source = file_source
        self._log = log_service
        self._thread: Optional[threading.Thread] = None
        self._cancel = threading.Event()
        self._pause = threading.Event()
        self._state_lock = threading.Lock()
        self._is_playing = False
        self._frame_delay_ms = 33  # ~30 fps
        self._start_frame = 0
        self.ExactFrames = False
        self.FinishedCancelled = False
        self.IsVideoSource = False
        self.CurrentVideoFrameCount = 0
        self._last_emit = 0.0

        self.on_frame_ready: Optional[Callable[[FrameData], None]] = None
        self.on_playback_finished: Optional[Callable[[], None]] = None
        self.on_error: Optional[Callable[[str], None]] = None
        # интервал между кадрами (мс) — для профиля «где подтормаживает»
        self.on_frame_timing: Optional[Callable[[float], None]] = None

    # ------------------------------------------------------------------ свойства
    @property
    def is_playing(self) -> bool:
        return self._is_playing

    IsPlaying = is_playing

    @property
    def is_paused(self) -> bool:
        return self._pause.is_set() and self._is_playing

    IsPaused = is_paused

    # ------------------------------------------------------------------ показ кадра
    def show_frame_at(self, file_path: str, frame_index: int) -> None:
        """Показать конкретный кадр без запуска воспроизведения."""
        if self._is_playing:
            return  # пусть сначала остановят прогон

        def worker():
            prev = self._thread
            if prev is not None and prev is not threading.current_thread():
                prev.join()
            if self._is_playing:
                return
            try:
                if self._file_source.is_image_file(file_path):
                    self.IsVideoSource = False
                    self.CurrentVideoFrameCount = 0
                    if self._file_source.open_image(file_path):
                        f = self._file_source.get_current_image_frame()
                        if f is not None:
                            f.SourcePath = file_path
                            self._emit_frame(f)
                    return
                if not self._file_source.is_video_file(file_path):
                    self._error("Unsupported file type")
                    return
                opened = self._file_source.open_video(file_path)
                if not opened:
                    self._error("Не удалось переоткрыть видео для перехода")
                    return
                self.IsVideoSource = True
                self.CurrentVideoFrameCount = opened[0]
                idx = min(max(frame_index, 0), max(0, opened[0] - 1))
                if not self._file_source.seek_frame(idx):
                    self._error(f"Seek к кадру {idx} не удался")
                    return
                fd = self._file_source.read_next_frame()
                if fd is not None:
                    fd.SourcePath = file_path
                    self._emit_frame(fd)
                else:
                    self._error(f"Не удалось прочитать кадр {idx}")
            except Exception as ex:  # noqa: BLE001
                self._error("ShowFrameAt: " + str(ex))

        self._thread = threading.Thread(target=worker, name="gridhound-showframe", daemon=True)
        self._thread.start()

    ShowFrameAt = show_frame_at

    def set_fps(self, fps: float) -> None:
        if fps and fps > 0:
            self._frame_delay_ms = max(1, int(1000 / fps))

    SetFps = set_fps

    # ------------------------------------------------------------------ транспорт
    def play(self, file_path: str, cancel_event: Optional[threading.Event] = None,
             start_frame: int = 0) -> None:
        if self._is_playing:
            # Уже играем (возможно, на паузе) — повторный play = снять паузу.
            self.set_paused(False)
            return

        self._start_frame = max(0, start_frame)
        self._is_playing = True
        self._pause.clear()  # не тащим старую паузу в новый прогон
        self.FinishedCancelled = False
        cancel = threading.Event()
        self._cancel = cancel
        if cancel_event is not None:
            # связать внешний токен с внутренним
            def relay():
                cancel_event.wait()
                cancel.set()
            threading.Thread(target=relay, daemon=True).start()
        prev = self._thread
        self._thread = threading.Thread(target=self._run, args=(file_path, prev, cancel),
                                        name="gridhound-pump", daemon=True)
        self._thread.start()

    Play = play

    def _run(self, file_path: str, prev: Optional[threading.Thread],
             cancel: threading.Event) -> None:
        # Прошлый прогон (если ещё дотухает после stop) дожидается ЗДЕСЬ, в фоне.
        if prev is not None:
            prev.join()
        try:
            self._is_playing = True
            if self._file_source.is_image_file(file_path):
                self._play_image(file_path)
            elif self._file_source.is_video_file(file_path):
                self._play_video(file_path, cancel)
            else:
                self._error("Unsupported file type")
        except Exception as ex:  # noqa: BLE001
            self._error(str(ex))
        finally:
            self._is_playing = False
            self.FinishedCancelled = cancel.is_set()
            if self.on_playback_finished:
                self.on_playback_finished()

    def stop(self) -> None:
        if not self._is_playing:
            return
        self._cancel.set()
        self._pause.clear()  # разбудить паузный цикл
        # Никаких join() на вызывающем (UI) потоке: помпа завершится сама за кадр.
        self._is_playing = False
        if self._log:
            self._log.info("Playback stopped")

    Stop = stop

    def wait_for_idle(self, timeout: Optional[float] = None) -> bool:
        """Дождаться завершения прогона и обработчика кадра (не блокируя UI надолго)."""
        thread = self._thread
        if thread is None:
            return True
        if thread is threading.current_thread():
            return True
        thread.join(timeout)
        return not thread.is_alive()

    WaitForIdle = wait_for_idle

    def pause(self) -> None:
        if not self._is_playing:
            return  # пауза «вхолостую» не должна оставлять взведённый флаг
        self.set_paused(not self._pause.is_set())

    Pause = pause

    def set_paused(self, paused: bool) -> None:
        if self._pause.is_set() == paused:
            return
        if paused:
            self._pause.set()
        else:
            self._pause.clear()
        if self._log:
            self._log.info("Paused" if paused else "Resumed")

    SetPaused = set_paused

    def resume(self) -> None:
        self.set_paused(False)

    Resume = resume

    # ------------------------------------------------------------------ внутреннее
    def _play_image(self, file_path: str) -> None:
        self.IsVideoSource = False
        self.CurrentVideoFrameCount = 0
        opened = self._file_source.open_image(file_path)
        if not opened:
            self._error(f"Failed to open image: {file_path}")
            return
        fd = self._file_source.get_current_image_frame()
        if fd is not None:
            fd.SourcePath = file_path
            self._emit_frame(fd)
        if self._log:
            self._log.info(f"Image displayed: {opened[0]}x{opened[1]}")

    def _play_video(self, file_path: str, cancel: threading.Event) -> None:
        opened = self._file_source.open_video(file_path)
        if not opened:
            self._error(f"Failed to open video: {file_path}")
            return
        frame_count, fps, _width, _height = opened
        self.set_fps(fps)
        self.IsVideoSource = True
        self.CurrentVideoFrameCount = frame_count
        if self._log:
            self._log.info(f"Video playback started: {frame_count} frames @ {fps} fps")

        frame_idx = min(max(self._start_frame, 0), max(0, frame_count - 1))
        first_frame = frame_idx
        self._file_source.seek_frame(frame_idx)
        # Темп считаем ОТ старта кадра, а не «sleep поверх обработки».
        frame_delay = self._frame_delay_ms
        while not cancel.is_set() and frame_idx < frame_count:
            while self._pause.is_set() and not cancel.is_set():
                time.sleep(0.05)
            if cancel.is_set():
                break
            started = time.perf_counter()
            fd = self._file_source.read_next_frame(raw_only=True)
            if fd is None:
                # Файл кончился раньше, чем обещал контейнер (VFR/обрезанный):
                # запоминаем реальную длину, иначе полоса кадров длиннее видео.
                if first_frame == 0 and frame_idx > 0 and frame_idx < frame_count:
                    self.CurrentVideoFrameCount = frame_idx
                    self._file_source.note_real_frame_count(file_path, frame_idx)
                    if self._log:
                        self._log.warn(f"Файл короче заявленного: {frame_idx} кадров вместо "
                                       f"{frame_count} — полоса кадров укорочена")
                break
            fd.SourcePath = file_path
            fd.IsStream = not self.ExactFrames
            self._emit_frame(fd)
            frame_idx += 1
            left_ms = frame_delay - (time.perf_counter() - started) * 1000.0
            if left_ms > 1:
                time.sleep(left_ms / 1000.0)

        self._file_source.close()
        if self._log:
            self._log.info(f"Video playback finished: {frame_idx}/{frame_count} frames")

    def _emit_frame(self, fd: FrameData) -> None:
        if self.on_frame_timing is not None:
            now = time.perf_counter()
            if self._last_emit:
                self.on_frame_timing((now - self._last_emit) * 1000.0)
            self._last_emit = now
        if self.on_frame_ready:
            self.on_frame_ready(fd)

    def _error(self, message: str) -> None:
        if self.on_error:
            self.on_error(message)
        if self._log:
            self._log.error(message)
