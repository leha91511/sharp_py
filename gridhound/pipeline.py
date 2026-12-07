"""Полный повторный анализ источника для экспорта — порт ExportFrames/ExportVideo
из ViewModels/MainViewModel.cs. Используется и GUI, и CLI.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import cv2

from .appearance import build_appearance
from .export_timeline import Replay
from .file_source import FileSourceService
from .log import LogService
from .models import Detection, FrameData
from .render import HighlightMode, RenderService
from .roi import RoiSchedule
from .selection import SelectionLogic
from .tracker import TrackerService


@dataclass
class ExportSettings:
    tracking: bool = True
    person_only: bool = False
    confidence: float = 0.45
    low: float = 0.10
    nms: float = 0.45
    active: bool = False
    highlight: HighlightMode = HighlightMode.Boxes
    roi: bool = False
    roi_every_frame: bool = False
    selection: Optional[Replay] = None


def detect_for_export(detector, raw, settings: ExportSettings, video: bool,
                      schedule: RoiSchedule, frame: int, seconds: float) -> List[Detection]:
    """Один проход детекции для экспорта (маски — если выбран контур/маска)."""
    detector.BuildMasks = int(settings.highlight) != 0
    conf = settings.low if (settings.tracking and video) else settings.confidence
    return detector.detect_with_roi(
        raw, conf, settings.nms,
        schedule.due(settings.roi, video, frame, seconds, every_frame=settings.roi_every_frame))


def _prepare(dets: List[Detection], fd: FrameData, seconds: float) -> None:
    for d in dets:
        d.FrameWidth = fd.Frame.shape[1]
        d.FrameHeight = fd.Frame.shape[0]
        d.FrameIndex = fd.FrameIndex
        d.SourceSeconds = seconds
        d.Appearance = build_appearance(fd.Frame, d)


def _imported_dets(imported: Dict[int, List[Detection]], index: int,
                   fd: FrameData, video: bool) -> List[Detection]:
    """Детекции из результатов поиска (копии: рендер правит IsSelected)."""
    dets = [d.copy() for d in imported.get(int(index), ())]
    for d in dets:
        d.FrameWidth = fd.Frame.shape[1] if fd.Frame is not None else d.FrameWidth
        d.FrameHeight = fd.Frame.shape[0] if fd.Frame is not None else d.FrameHeight
        d.FrameIndex = index
        d.SourceSeconds = fd.Timestamp / 1000.0 if video else float("nan")
    return dets


def _write_manifest(path: str, payload: dict) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)


def export_frames(source_path: str, folder: str, detector, render: RenderService,
                  settings: ExportSettings, marks: Sequence[int] = (),
                  log: Optional[LogService] = None,
                  progress: Optional[Callable[[int, int, int], None]] = None,
                  every: Callable[[int], bool] | None = None,
                  imported: Optional[Dict[int, List[Detection]]] = None) -> int:
    """Экспорт кадров с боксами. Возвращает количество сохранённых файлов.

    `imported` — результаты поиска по кадрам. Если они переданы, кадры рисуются
    ровно по ним (включая рёберные докатки краёв и провалов), без повторного
    инференса: на сохранении видно то же, что в предпросмотре.
    """
    log = log or LogService()
    video = FileSourceService.is_video_file(source_path)
    wanted = sorted(set(int(m) for m in marks))
    selective = len(wanted) > 0
    wanted_set = set(wanted)

    fss = FileSourceService(log)  # свой capture — не мешает UI-потоку
    tracker = TrackerService(None) if settings.tracking else None
    schedule = RoiSchedule()
    selected = settings.selection
    base_name = os.path.splitext(os.path.basename(source_path))[0]
    saved = 0
    processed = 0
    total = len(wanted) if selective else (1 if not video else 0)

    def process(fd: FrameData, force_save: bool) -> None:
        nonlocal saved, processed
        processed += 1
        if imported is not None:
            dets = _imported_dets(imported, fd.FrameIndex, fd, video)
        else:
            dets = detect_for_export(detector, fd.Frame, settings, video, schedule,
                                     fd.FrameIndex, fd.Timestamp / 1000.0)
        if settings.person_only:
            dets = [d for d in dets if d.ClassName == "person"]
        _prepare(dets, fd, fd.Timestamp / 1000.0 if video else float("nan"))
        if tracker is not None and imported is None:
            dets = tracker.update(dets, settings.confidence, settings.low, fd.Timestamp / 1000.0)
        if selected is not None:
            dets = selected.select(dets, fd.FrameIndex, fd.Timestamp / 1000.0,
                                   settings.active, tracker.reanchor if tracker else None)
        if dets or force_save:
            annotated = render.draw_detections(fd.Frame, dets, settings.highlight)
            path = os.path.join(folder, f"{base_name}_f{fd.FrameIndex:05d}.jpg")
            if cv2.imwrite(path, annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 92]):
                saved += 1

    try:
        if FileSourceService.is_image_file(source_path):
            opened = fss.open_image(source_path)
            if not opened:
                raise RuntimeError("Не удалось открыть изображение")
            fd = fss.get_current_image_frame()
            if fd is not None:
                process(fd, True)
        else:
            opened = fss.open_video(source_path)
            if not opened:
                raise RuntimeError("Не удалось открыть видео")
            frame_count = opened[0]
            if not selective and frame_count > 0:
                total = frame_count
            fss.seek_frame(0)
            # Проходим и промежуточные кадры: редкие seek не должны ломать трекинг.
            while True:
                fd = fss.read_next_frame()
                if fd is None:
                    break
                save = (not selective) or (fd.FrameIndex in wanted_set)
                if save:
                    process(fd, selective)
                    if progress:
                        progress(processed, total, saved)
                else:
                    if imported is not None:
                        dets = _imported_dets(imported, fd.FrameIndex, fd, video)
                    else:
                        dets = detect_for_export(detector, fd.Frame, settings, video, schedule,
                                                fd.FrameIndex, fd.Timestamp / 1000.0)
                    if settings.person_only:
                        dets = [d for d in dets if d.ClassName == "person"]
                    _prepare(dets, fd, fd.Timestamp / 1000.0 if video else float("nan"))
                    if tracker is not None and imported is None:
                        dets = tracker.update(dets, settings.confidence, settings.low,
                                              fd.Timestamp / 1000.0)
                    if selected is not None:
                        selected.select(dets, fd.FrameIndex, fd.Timestamp / 1000.0,
                                        settings.active, tracker.reanchor if tracker else None)
                if every is not None:
                    every(fd.FrameIndex)
            log.info(f"Экспорт: обработано кадров {processed}")

        manifest = {
            "analysis_mode": ("search_replay" if imported is not None
                              else "full_reanalysis"),
            "source": source_path,
            "saved_files": saved,
            "marked_frames": wanted,
            "selection_actions": selected.describe() if selected is not None else [],
            "settings": {
                "tracking": settings.tracking, "person_only": settings.person_only,
                "confidence": settings.confidence, "low": settings.low,
                "nms": settings.nms, "active": settings.active,
                "roi": settings.roi, "roi_every_frame": settings.roi_every_frame,
            },
            "note": ("Selected periods only if selection history exists. Marked frames are "
                     "saved even without accepted detections. Not identical to view "
                     "observations."),
        }
        _write_manifest(os.path.join(folder, base_name + "_frames.metadata.json"), manifest)
        return saved
    finally:
        fss.close()


def export_video(source_path: str, out_path: str, detector, render: RenderService,
                 settings: ExportSettings, log: Optional[LogService] = None,
                 progress: Optional[Callable[[int, int], None]] = None,
                 imported: Optional[Dict[int, List[Detection]]] = None) -> int:
    """Экспорт видео с обводкой. Возвращает число записанных кадров."""
    log = log or LogService()
    if os.path.abspath(out_path) == os.path.abspath(source_path):
        raise ValueError("Нельзя записывать экспорт поверх исходного видео. Выбери другое имя.")

    fss = FileSourceService(log)
    tracker = TrackerService(None) if settings.tracking else None
    schedule = RoiSchedule()
    selected = settings.selection
    written = 0
    writer: Optional[cv2.VideoWriter] = None
    try:
        opened = fss.open_video(source_path)
        if not opened:
            raise RuntimeError("Не удалось открыть видео")
        frame_count = opened[0]
        fps = fss.ExactFps
        fss.seek_frame(0)

        avi = os.path.splitext(out_path)[1].lower() == ".avi"
        # mp4v/MJPG гарантированно пишет встроенный ffmpeg-бэкенд opencv;
        # avc1 — вторым номером (если H.264-энкодер в сборке есть).
        codec_ids = ["MJPG"] if avi else ["mp4v", "avc1"]

        processed = 0
        while True:
            fd = fss.read_next_frame()
            if fd is None:
                break
            try:
                dets: List[Detection] = []
                if imported is not None:
                    dets = _imported_dets(imported, fd.FrameIndex, fd, True)
                    if settings.person_only:
                        dets = [d for d in dets if d.ClassName == "person"]
                    _prepare(dets, fd, fd.Timestamp / 1000.0)
                elif fd.Frame is not None and fd.Frame.size:
                    dets = detect_for_export(detector, fd.Frame, settings, True, schedule,
                                             fd.FrameIndex, fd.Timestamp / 1000.0)
                    if settings.person_only:
                        dets = [d for d in dets if d.ClassName == "person"]
                    _prepare(dets, fd, fd.Timestamp / 1000.0)
                    if tracker is not None:
                        dets = tracker.update(dets, settings.confidence, settings.low,
                                              fd.Timestamp / 1000.0)
                if selected is not None:
                    dets = selected.select(dets, fd.FrameIndex, fd.Timestamp / 1000.0,
                                           settings.active, tracker.reanchor if tracker else None)
                annotated = render.draw_detections(fd.Frame, dets, settings.highlight)
                if annotated.size == 0:
                    continue
                if writer is None:
                    # размер берём из ПЕРВОГО реального кадра, не из свойств потока
                    height, width = annotated.shape[:2]
                    for codec in codec_ids:
                        fourcc = cv2.VideoWriter_fourcc(*codec)
                        candidate = cv2.VideoWriter(out_path, fourcc, fps, (width, height), True)
                        if candidate.isOpened():
                            writer = candidate
                            log.info(f"Видеоэкспорт: кодек {codec}, {width}x{height} @ {fps} fps")
                            break
                        candidate.release()
                        if os.path.exists(out_path):
                            try:
                                os.remove(out_path)
                            except OSError:
                                pass
                    if writer is None:
                        raise RuntimeError("Ни один видео-кодек не открылся "
                                           "(mp4v/avc1 или MJPG для .avi)")
                writer.write(annotated)
                written += 1
            finally:
                pass
            processed += 1
            if progress:
                progress(processed, max(frame_count, processed + 1))

        if written == 0:
            if os.path.exists(out_path):
                try:
                    os.remove(out_path)
                except OSError:
                    pass
            raise RuntimeError("Не записано ни одного кадра — пустой файл удалён")

        manifest = {
            "analysis_mode": ("search_replay" if imported is not None
                              else "full_reanalysis"),
            "source": source_path,
            "first_source_frame": 0,
            "frames_written": written,
            "output_fps": fss.ExactFps,
            "audio_included": False,
            "selection_actions": selected.describe() if selected is not None else [],
            "settings": {
                "tracking": settings.tracking, "person_only": settings.person_only,
                "confidence": settings.confidence, "low": settings.low,
                "nms": settings.nms, "active": settings.active,
                "roi": settings.roi, "roi_every_frame": settings.roi_every_frame,
            },
            "note": ("Constant frame rate output. Selection actions replayed at original "
                     "frame indices; not identical to view observations."),
        }
        _write_manifest(out_path + ".metadata.json", manifest)
        return written
    finally:
        if writer is not None:
            writer.release()  # дописать атом-бокс mp4 — без этого файл «битый»
        fss.close()


def detect_source(source_path: str, detector, settings: ExportSettings,
                  log: Optional[LogService] = None,
                  progress: Optional[Callable[[int, int], None]] = None
                  ) -> List[Detection]:
    """Полный анализ источника без записи файлов: только детекции/треки/выбор.

    Ровно тот же порядок, что в экспорте (трекер + история выбора), чтобы результат
    совпадал с CSV/JSON-выгрузками экспорта.
    """
    log = log or LogService()
    video = FileSourceService.is_video_file(source_path)
    fss = FileSourceService(log)
    tracker = TrackerService(None) if settings.tracking else None
    schedule = RoiSchedule()
    out: List[Detection] = []
    try:
        if FileSourceService.is_image_file(source_path):
            if not fss.open_image(source_path):
                raise RuntimeError("Не удалось открыть изображение")
            fd = fss.get_current_image_frame()
            image_frames: List[FrameData] = [fd] if fd is not None else []
        else:
            image_frames = []
            opened = fss.open_video(source_path)
            if not opened:
                raise RuntimeError("Не удалось открыть видео")
            fss.seek_frame(0)

        if video:
            index = 0
            while True:
                fd = fss.read_next_frame()
                if fd is None:
                    break
                dets = detect_for_export(detector, fd.Frame, settings, True, schedule,
                                         fd.FrameIndex, fd.Timestamp / 1000.0)
                if settings.person_only:
                    dets = [d for d in dets if d.ClassName == "person"]
                _prepare(dets, fd, fd.Timestamp / 1000.0)
                if tracker is not None:
                    dets = tracker.update(dets, settings.confidence, settings.low,
                                          fd.Timestamp / 1000.0)
                if settings.selection is not None:
                    dets = settings.selection.select(
                        dets, fd.FrameIndex, fd.Timestamp / 1000.0, settings.active,
                        tracker.reanchor if tracker else None)
                out.extend(dets)
                index += 1
                if progress:
                    progress(index, 0)
        else:
            for fd in image_frames:
                dets = detect_for_export(detector, fd.Frame, settings, False, schedule,
                                         fd.FrameIndex, float("nan"))
                if settings.person_only:
                    dets = [d for d in dets if d.ClassName == "person"]
                _prepare(dets, fd, float("nan"))
                if tracker is not None:
                    dets = tracker.update(dets)
                out.extend(dets)
        return out
    finally:
        fss.close()
