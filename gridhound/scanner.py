"""Предварительный поиск объектов в отдельном процессе (кнопка «НАЙТИ ОБЪЕКТЫ»).

Зачем: считать детекции в том же процессе, что рисует видео, — значит делить с ним
ядра, GIL и память. Поэтому тяжёлый проход (особенно режим «Точность» с тайлами)
выполняется отдельным процессом, а результат пишется в файл построчно:

    {"f": 0, "t": 0.0, "d": [["person", 0.91, 100, 40, 64, 210], ...]}

Основной процесс тем временем проигрывает видео и показывает уже посчитанное:
достаточно дочитать готовые строки. Формат простой, дописываемый, без зависимостей —
главный процесс может читать файл на ходу и не ждать конца сканирования.

Режимы:
  * «Скорость»  — один проход по кадру (как обычный прогон);
  * «Точность»  — тайлы не крупнее 210×160, мозаика 3×3 в одну инференцию,
    окна с наложением в один тайл (см. `tilescan.py`).
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2

from . import tilescan
from .detector import DetectorService, find_model
from .log import LogService


@dataclass
class ScanSettings:
    video_path: str
    out_path: str
    model_path: str = ""
    accuracy: bool = False
    confidence: float = 0.25
    nms: float = 0.45
    person_only: bool = False
    tile_w: int = tilescan.DEFAULT_TILE_W
    tile_h: int = tilescan.DEFAULT_TILE_H
    mosaic: int = tilescan.DEFAULT_MOSAIC
    include_full_frame: bool = True  # + один обычный проход (объекты крупнее окна)
    max_frames: int = 0          # 0 = все
    warmup: bool = False
    build_masks: bool = True     # seg-модель: сохраняем полигоны, чтобы «контур» и
                                 # «маска» рисовались при просмотре без инференса
    workers: int = 4             # сколько кадров считать одновременно (пакет на кадр)
    intra_op_threads: int = 0    # потоков внутри одной сессии; 0 = «ядра / workers»
    low_confidence: float = 0.10  # слабые детекции тоже пишем в файл: по ним
                                 # подтверждённый трек продолжается, когда объект
                                 # обрезан краем кадра или частично перекрыт.
                                 # В RESULT они не попадают (флаг weak).

    def resolve_model(self, assets_dir: str) -> str:
        return self.model_path or (find_model(assets_dir) or "")


def _detections_to_rows(dets, strong_threshold: Optional[float] = None) -> List[list]:
    """Строка файла результатов: 8 полей + флаг «слабая» (9-е).

    `strong_threshold` — основной порог поиска: всё, что ниже, помечается как
    слабая детекция (она годится только для продления уже подтверждённого трека,
    но не создаёт объект в RESULT).
    """
    rows = []
    for d in dets:
        poly = None
        if getattr(d, "MaskPolygon", None):
            poly = [int(round(v)) for v in d.MaskPolygon]
        weak = 0
        if strong_threshold is not None and float(d.Confidence) < float(strong_threshold):
            weak = 1
        rows.append([d.ClassName, round(float(d.Confidence), 4), int(d.X), int(d.Y),
                     int(d.Width), int(d.Height),
                     (d.TrackId if d.TrackId is not None else None), poly, weak])
    return rows


def track_frame_counts(dets_by_frame) -> Dict[int, int]:
    """Сколько РАЗНЫХ кадров встречается каждый трек (TrackId) в результатах поиска."""
    frames: Dict[int, set] = {}
    for frame, dets in dets_by_frame.items():
        for d in dets:
            if getattr(d, "TrackId", None) is None:
                continue
            frames.setdefault(int(d.TrackId), set()).add(frame)
    return {tid: len(seen) for tid, seen in frames.items()}


def drop_short_tracks(dets_by_frame, min_frames: int = 2) -> Dict[int, int]:
    """Сборщик мусора поиска: убрать объекты, встречающиеся меньше `min_frames` кадров.

    При «точном» поиске (тайлы) нейросеть иногда выдаёт одиночные случайные
    попадания: на одном кадре часть дорожной разметки распознаётся как `boat`,
    хотя на всех остальных кадрах этого объекта нет вовсе. Такие вхождения идут
    в RESULT отдельной строкой с счётчиком «кадров 1» и только мешают смотреть
    за выбранными объектами, поэтому в конце поиска они выбрасываются.

    Работает по уже проставленным `TrackId` (их ставит SORT при сборке объектов),
    изменяет переданный словарь «кадр → детекции» и возвращает
    `{track_id: сколько кадров было}` для отчёта. Вызывать под блокировкой кэша.
    """
    counts = track_frame_counts(dets_by_frame)
    dropped = {tid: n for tid, n in counts.items() if n < max(2, int(min_frames))}
    if not dropped:
        return {}
    for frame, dets in dets_by_frame.items():
        kept = [d for d in dets
                if getattr(d, "TrackId", None) is None or int(d.TrackId) not in dropped]
        if len(kept) != len(dets):
            dets_by_frame[frame] = kept
    return dropped


def rows_to_detections(rows: List[list]):  # -> List[Detection]
    from .models import Detection

    out = []
    for row in rows:
        try:
            cls, conf, x, y, w, h = row[0], float(row[1]), int(row[2]), int(row[3]), \
                int(row[4]), int(row[5])
        except (IndexError, TypeError, ValueError):
            continue
        det = Detection(cls, conf, x, y, w, h)
        if len(row) > 7 and row[7]:
            det.MaskPolygon = [float(v) for v in row[7]]
        if len(row) > 6 and row[6] is not None:
            det.TrackId = int(row[6])
        if len(row) > 8 and row[8]:
            det.IsWeak = True
        out.append(det)
    return out


def scan_video(settings: ScanSettings, progress=None, should_stop=None) -> Dict[str, object]:
    """Сканировать видео. Вызывается В РАБОЧЕМ ПРОЦЕССЕ (или напрямую в тестах)."""
    started = time.time()
    log = LogService()
    model_path = settings.model_path
    if not model_path or not os.path.isfile(model_path):
        raise FileNotFoundError("модель .onnx не найдена — сканировать нечем")
    workers = max(1, int(getattr(settings, "workers", 1) or 1))
    # Сессия потокобезопасна, поэтому кадры можно считать одновременно; но её
    # внутренние потоки делят те же ядра, так что при N потоках даём ей ядра/N.
    intra = int(getattr(settings, "intra_op_threads", 0) or 0)
    if intra <= 0:
        intra = max(1, (os.cpu_count() or 2) // workers)
    detector = DetectorService(model_path, log, intra_op_threads=intra)
    # Полигоны нужны для режимов «контур/маска» при просмотре: считаем их здесь,
    # один раз, чтобы Play ничего не вычислял на лету.
    detector.BuildMasks = bool(getattr(settings, "build_masks", True)
                               and detector.is_seg_model)

    cap = cv2.VideoCapture(settings.video_path)
    if not cap.isOpened():
        raise RuntimeError(f"не открыть видео: {settings.video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 25.0
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    limit = settings.max_frames if settings.max_frames > 0 else total
    windows = None
    if settings.accuracy:
        windows = tilescan.plan_tiles(width, height, settings.tile_w, settings.tile_h,
                                      settings.mosaic)

    os.makedirs(os.path.dirname(os.path.abspath(settings.out_path)), exist_ok=True)
    processed = 0
    objects = 0
    index = 0
    low = max(0.0, min(float(getattr(settings, "low_confidence", 0.0) or 0.0),
                       float(settings.confidence)))
    workers = max(1, int(getattr(settings, "workers", 1) or 1))

    def scan_one(frame) -> list:
        """Пакет на один кадр: он сам и все его сегменты — в одной задаче."""
        if settings.accuracy:
            dets = tilescan.scan_frame(detector, frame, low,
                                       settings.nms, settings.tile_w, settings.tile_h,
                                       settings.mosaic, windows,
                                       settings.include_full_frame)
        else:
            dets = detector.detect(frame, low, settings.nms)
        if settings.person_only:
            dets = [d for d in dets if d.ClassName == "person"]
        return dets

    def write_frame(sink, frame_index: int, dets) -> None:
        sink.write(json.dumps({"f": frame_index, "t": round(frame_index / fps, 4),
                               "d": _detections_to_rows(
                                   dets, strong_threshold=settings.confidence)},
                              ensure_ascii=False) + "\n")
        sink.flush()

    with open(settings.out_path, "w", encoding="utf-8") as sink:
        if workers == 1:
            while index < limit:
                if should_stop is not None and should_stop():
                    break
                ok, frame = cap.read()
                if not ok:
                    break
                dets = scan_one(frame)
                write_frame(sink, index, dets)
                processed += 1
                objects += len(dets)
                if progress is not None:
                    progress(index + 1, total or limit)
                index += 1
        else:
            # Кадры читаются по порядку, считаются — в несколько потоков, а
            # пишутся строго по порядку: файл остаётся построчным и читаемым
            # снаружи (Play дочитывает его на ходу).
            with ThreadPoolExecutor(max_workers=workers,
                                    thread_name_prefix="scan") as pool:
                pending: Dict[int, object] = {}
                next_write = 0
                while next_write < limit:
                    if should_stop is not None and should_stop():
                        break
                    while len(pending) < workers * 2 and index < limit:
                        ok, frame = cap.read()
                        if not ok:
                            limit = index       # видео кончилось раньше
                            break
                        pending[index] = pool.submit(scan_one, frame)
                        index += 1
                    if not pending:
                        break
                    done = next_write
                    if done not in pending:            # кадр не прочитался
                        break
                    dets = pending.pop(done).result()
                    write_frame(sink, done, dets)
                    processed += 1
                    objects += len(dets)
                    if progress is not None:
                        progress(done + 1, total or limit)
                    next_write += 1
    cap.release()
    return {
        "frames": processed,
        "total": total or limit,
        "objects": objects,
        "seconds": round(time.time() - started, 2),
        "accuracy": bool(settings.accuracy),
        "out_path": settings.out_path,
    }


def scan_worker(settings: ScanSettings, queue, assets_dir: str = "") -> None:
    """Точка входа рабочего процесса: шлёт прогресс в очередь, результат — в файл."""
    stop_flag = {"stop": False}

    def report(done: int, total: int) -> None:
        try:
            queue.put(("progress", done, total))
        except Exception:  # noqa: BLE001 - очередь могла закрыться
            stop_flag["stop"] = True

    try:
        if not settings.model_path:
            settings.model_path = settings.resolve_model(assets_dir or "Assets")
        summary = scan_video(settings, report, lambda: stop_flag["stop"])
        queue.put(("done", summary))
    except Exception as ex:  # noqa: BLE001 - процесс не должен падать молча
        try:
            queue.put(("error", str(ex)))
        except Exception:  # noqa: BLE001
            pass


def read_results(path: str, skip: int = 0) -> Tuple[Dict[int, List[list]], int]:
    """Дочитать готовые строки файла: {кадр: строки детекций}, новое смещение (в байтах)."""
    results: Dict[int, List[list]] = {}
    if not path or not os.path.isfile(path):
        return results, skip
    with open(path, "rb") as src:
        src.seek(skip)
        while True:
            raw = src.readline()
            if not raw:
                break
            if not raw.endswith(b"\n"):
                break  # недописанная строка — подождём следующего чтения
            skip += len(raw)
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            frame = int(payload.get("f", -1))
            if frame < 0:
                continue
            results[frame] = payload.get("d", [])
    return results, skip
