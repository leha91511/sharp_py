"""Командный интерфейс GridHound (без GUI).

    python -m gridhound.cli gui
    python -m gridhound.cli detect samples/crosswalk.jpg -o out/det.csv
    python -m gridhound.cli detect clip.mp4 -o out/det.json --format json
    python -m gridhound.cli frames clip.mp4 out/frames --marks 10,20,30
    python -m gridhound.cli video clip.mp4 out/annotated.mp4 --highlight both
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import List

from .detector import DetectorService, find_model
from .export_serial import to_csv, to_json
from .file_source import FileSourceService
from .log import LogService
from .pipeline import ExportSettings, detect_source, export_frames, export_video
from .render import HighlightMode, RenderService
from . import tilescan

HIGHLIGHT = {"boxes": HighlightMode.Boxes, "contours": HighlightMode.Contours,
             "both": HighlightMode.Both, "mask": HighlightMode.MaskFill}

DEFAULT_ASSETS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                              "Assets")


def _make_log(quiet: bool) -> LogService:
    log = LogService()
    if not quiet:
        log.add_listener(lambda entry: entry is not None and print(str(entry), file=sys.stderr))
    return log


def _make_detector(assets: str, log: LogService) -> DetectorService:
    model = find_model(assets)
    if model is None:
        raise SystemExit(f"Модель .onnx не найдена в {assets}. "
                         f"Экспорт: yolo export model=yolov8n.pt format=onnx imgsz=640")
    log.info(f"Модель: {os.path.basename(model)}")
    return DetectorService(model, log)


def _settings(args) -> ExportSettings:
    return ExportSettings(
        tracking=not args.no_track,
        person_only=args.person_only,
        confidence=args.conf,
        low=min(0.10, args.conf),
        nms=args.nms,
        active=args.active,
        highlight=HIGHLIGHT[args.highlight],
        roi=args.roi,
        roi_every_frame=args.roi_every_frame,
    )


def cmd_detect(args) -> int:
    log = _make_log(args.quiet)
    detector = _make_detector(args.assets, log)
    settings = _settings(args)
    rows = detect_source(args.source, detector, settings, log)
    rows.sort(key=lambda d: (d.FrameIndex, d.TrackId if d.TrackId is not None else 0))
    out = args.output or (os.path.splitext(os.path.basename(args.source))[0] + "_detections."
                          + args.format)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8-sig" if args.format == "csv" else "utf-8",
              newline="") as fh:
        fh.write(to_csv(rows) if args.format == "csv" else to_json(rows))
    print(f"{len(rows)} наблюдений -> {out}")
    return 0


def cmd_frames(args) -> int:
    log = _make_log(args.quiet)
    detector = _make_detector(args.assets, log)
    settings = _settings(args)
    marks = [int(x) for x in args.marks.split(",") if x.strip()] if args.marks else []
    os.makedirs(args.outdir, exist_ok=True)

    def progress(processed, total, saved):
        if processed % 25 == 0:
            print(f"  обработано {processed}, сохранено {saved}", file=sys.stderr)

    saved = export_frames(args.source, args.outdir, detector, RenderService(log),
                          settings, marks, log, progress=progress)
    print(f"Кадров сохранено: {saved} -> {args.outdir}")
    return 0


def cmd_video(args) -> int:
    log = _make_log(args.quiet)
    detector = _make_detector(args.assets, log)
    settings = _settings(args)

    def progress(processed, total):
        if processed % 25 == 0:
            print(f"  кадр {processed}/{total}", file=sys.stderr)

    written = export_video(args.source, args.output, detector, RenderService(log),
                           settings, log, progress=progress)
    print(f"Кадров записано: {written} -> {args.output}")
    return 0


def cmd_models(args) -> int:
    print(f"Assets: {args.assets}")
    if not os.path.isdir(args.assets):
        print("  (каталог отсутствует)")
        return 1
    files = sorted(f for f in os.listdir(args.assets) if f.lower().endswith(".onnx"))
    if not files:
        print("  .onnx не найдено")
        return 1
    for f in files:
        print(f"  {f}")
    print(f"Выбрана: {os.path.basename(find_model(args.assets) or '-')}")
    return 0


def _pip_install_onnxruntime() -> None:
    """doctor --install: поставить onnxruntime именно в запущенный интерпретатор."""
    import subprocess

    pkg = "onnxruntime-directml" if os.name == "nt" and "--gpu" in sys.argv else "onnxruntime"
    print(f"Устанавливаю {pkg} в {sys.executable} ...")
    proc = subprocess.run([sys.executable, "-m", "pip", "install", "--upgrade", pkg],
                          capture_output=True, text=True)
    tail = (proc.stdout or proc.stderr or "").strip().splitlines()[-6:]
    print("  " + "\n  ".join(tail))
    print("  -> ок" if proc.returncode == 0 else f"  -> pip вернул код {proc.returncode}")


def cmd_doctor(args) -> int:
    """Диагностика: почему нет боксов. Проверяет окружение, модель и один инференс."""
    import cv2
    import numpy as np

    print("GridHound doctor")
    print(f"  python      : {sys.version.split()[0]}")
    print(f"  интерпретатор: {sys.executable}")
    print(f"  numpy       : {np.__version__}")
    print(f"  opencv      : {cv2.__version__}")
    if args.install:
        _pip_install_onnxruntime()
    try:
        import onnxruntime as ort
        print(f"  onnxruntime : {ort.__version__}")
        providers = ort.get_available_providers()
        print(f"  providers   : {', '.join(providers)}")
    except Exception as ex:  # noqa: BLE001
        print(f"  onnxruntime : НЕ УСТАНОВЛЕН ({ex})")
        print(f"  -> это и есть причина отсутствия боксов. Установите именно в этот "
              f"интерпретатор:\n     {sys.executable} -m pip install onnxruntime\n"
              "     (Windows с GPU/DirectML: onnxruntime-directml)")
    print(f"  assets      : {args.assets}")
    if not os.path.isdir(args.assets):
        print("  -> каталога нет: создайте Assets/ и положите .onnx (или укажите --assets)")
    else:
        onnx = sorted(f for f in os.listdir(args.assets) if f.lower().endswith(".onnx"))
        print(f"  .onnx файлы : {', '.join(onnx) if onnx else 'НЕТ'}")
        if not onnx:
            print("  -> положите yolov8n.onnx в Assets/ "
                  "(yolo export model=yolov8n.pt format=onnx imgsz=640)")

    log = _make_log(False)
    try:
        detector = _make_detector(args.assets, log)
    except SystemExit as ex:
        print(f"  модель      : ОШИБКА ({ex})")
        return 2

    print(f"  выбрана     : {os.path.basename(detector.model_path)}")
    print(f"  вход        : {detector.net_size[0]}x{detector.net_size[1]}")
    print(f"  выход       : {detector._det_out_name} "
          f"(формат {detector.output_format.name})")  # noqa: SLF001
    print(f"  seg-модель  : {'да' if detector.is_seg_model else 'нет'}")

    frame = None
    if args.source:
        if not os.path.isfile(args.source):
            print(f"  источник    : файл не найден: {args.source}")
            return 2
        src = FileSourceService(log)
        if FileSourceService.is_image_file(args.source):
            src.open_image(args.source)
            fd = src.get_current_image_frame()
        else:
            src.open_video(args.source)
            src.seek_frame(0)
            fd = src.read_next_frame()
        frame = fd.Frame if fd is not None else None
        src.close()
    if frame is None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[:] = 60
        cv2.rectangle(frame, (200, 120), (440, 460), (220, 210, 200), -1)
        print("  источник    : синтетический кадр (укажите --source для проверки на файле)")

    dets = detector.detect(frame, args.conf, args.nms)
    print(f"  детекций    : {len(dets)} (conf={args.conf}, nms={args.nms})")
    if dets:
        for d in dets[:5]:
            print(f"    - {d.ClassName} {d.Confidence:.2f} "
                  f"({d.X},{d.Y},{d.Width}x{d.Height})")
        print("  ИТОГ        : инференс работает, боксы появятся")
    else:
        print("  ИТОГ        : инференс прошёл, но объектов не найдено.")
        if not args.source:
            print("    (на синтетическом кадре объектов COCO обычно нет — это норма; "
                  "проверьте на реальном файле через --source)")
        else:
            print("    проверьте: порог --conf (например 0.25), класс --person-only, "
                  "и что модель действительно YOLO (COCO)")
    if args.highlight in ("contours", "both", "mask") and not detector.is_seg_model:
        print("  ВНИМАНИЕ    : контуры/маска требуют seg-модель (*seg*.onnx в Assets/)")
    return 0


def cmd_scan(args) -> int:
    """Предварительный поиск объектов в видео -> JSONL (по строке на кадр)."""
    from .scanner import ScanSettings, scan_video

    log = _make_log(args.quiet)
    detector_model = find_model(args.assets)
    if detector_model is None:
        print(f"Модель .onnx не найдена в {args.assets}")
        return 2
    out = args.output or (os.path.splitext(os.path.basename(args.source))[0] + "_scan.jsonl")
    settings = ScanSettings(video_path=args.source, out_path=out,
                            model_path=detector_model, accuracy=args.accuracy,
                            confidence=args.conf, nms=args.nms,
                            person_only=args.person_only,
                            tile_w=args.tile_w, tile_h=args.tile_h, mosaic=args.mosaic,
                            workers=args.workers)
    if args.accuracy:
        print(f"режим «точность»: тайлы {args.tile_w}x{args.tile_h}, мозаика "
              f"{args.mosaic}x{args.mosaic}, окна с наложением в один тайл")
    last = [0.0]

    def report(done, total):
        now = time.time()
        if now - last[0] < 0.5 and done < total:
            return
        last[0] = now
        percent = int(round(done * 100.0 / total)) if total else 0
        print(f"  {done}/{total} ({percent}%)", end="\r", flush=True)

    summary = scan_video(settings, report)
    print(" " * 40, end="\r")
    print(f"готово: кадров {summary['frames']}, объектов {summary['objects']}, "
          f"{summary['seconds']} c -> {summary['out_path']}")
    return 0


def cmd_gui(args) -> int:
    from .gui import run_gui
    return run_gui(assets_dir=args.assets)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gridhound",
        description="GridHound (Python): детекция и отслеживание объектов на видео и фото.")
    parser.add_argument("--assets", default=DEFAULT_ASSETS,
                        help="каталог с .onnx моделями (по умолчанию ./Assets)")
    sub = parser.add_subparsers(dest="command")

    def add_common(p):
        p.add_argument("--conf", type=float, default=0.45, help="порог уверенности")
        p.add_argument("--nms", type=float, default=0.45, help="порог NMS")
        p.add_argument("--no-track", action="store_true", help="без трекинга")
        p.add_argument("--person-only", action="store_true", help="только person")
        p.add_argument("--active", action="store_true", help="активный ре-захват выбора")
        p.add_argument("--roi", action="store_true", help="доп. проход по центральному кропу")
        p.add_argument("--roi-every-frame", action="store_true",
                       help="ROI на каждый кадр (тяжелее)")
        p.add_argument("--highlight", default="boxes", choices=list(HIGHLIGHT),
                       help="режим подсветки (contours/both/mask требуют seg-модель)")
        p.add_argument("--quiet", action="store_true", help="не печатать лог")

    p_detect = sub.add_parser("detect", help="анализ видео/фото -> CSV или JSON")
    p_detect.add_argument("source")
    p_detect.add_argument("-o", "--output")
    p_detect.add_argument("--format", default="csv", choices=["csv", "json"])
    add_common(p_detect)
    p_detect.set_defaults(func=cmd_detect)

    p_frames = sub.add_parser("frames", help="экспорт кадров с обводкой")
    p_frames.add_argument("source")
    p_frames.add_argument("outdir")
    p_frames.add_argument("--marks", default="",
                          help="номера кадров через запятую (пусто = все кадры с детекциями)")
    add_common(p_frames)
    p_frames.set_defaults(func=cmd_frames)

    p_video = sub.add_parser("video", help="экспорт видео с обводкой")
    p_video.add_argument("source")
    p_video.add_argument("output")
    add_common(p_video)
    p_video.set_defaults(func=cmd_video)

    p_models = sub.add_parser("models", help="проверить, какие .onnx видит приложение")
    p_models.set_defaults(func=cmd_models)

    p_doc = sub.add_parser("doctor", help="диагностика: почему нет боксов")
    p_doc.add_argument("--source", default="", help="проверить инференс на этом файле")
    p_doc.add_argument("--conf", type=float, default=0.25)
    p_doc.add_argument("--nms", type=float, default=0.45)
    p_doc.add_argument("--highlight", default="boxes", choices=list(HIGHLIGHT))
    p_doc.add_argument("--install", action="store_true",
                       help="поставить onnxruntime в текущий интерпретатор (--gpu для DirectML)")
    p_doc.add_argument("--gpu", action="store_true", help="с --install: onnxruntime-directml")
    p_doc.set_defaults(func=cmd_doctor)

    p_scan = sub.add_parser("scan", help="предварительный поиск объектов -> JSONL")
    p_scan.add_argument("source", help="видео")
    p_scan.add_argument("-o", "--output", default="", help="куда писать JSONL")
    p_scan.add_argument("--accuracy", action="store_true",
                        help="режим «точность»: тайлы с наложением (медленно)")
    p_scan.add_argument("--tile-w", type=int, default=tilescan.DEFAULT_TILE_W)
    p_scan.add_argument("--tile-h", type=int, default=tilescan.DEFAULT_TILE_H)
    p_scan.add_argument("--mosaic", type=int, default=tilescan.DEFAULT_MOSAIC,
                        help="сколько тайлов в одну инференцию (3 = 3x3)")
    p_scan.add_argument("--conf", type=float, default=0.45)
    p_scan.add_argument("--nms", type=float, default=0.45)
    p_scan.add_argument("--person-only", action="store_true")
    p_scan.add_argument("--workers", type=int, default=4,
                        help="сколько кадров считать одновременно (пакет на кадр)")
    p_scan.add_argument("--quiet", action="store_true", help="не печатать лог")
    p_scan.set_defaults(func=cmd_scan)

    p_gui = sub.add_parser("gui", help="запустить графический интерфейс (tkinter)")
    p_gui.set_defaults(func=cmd_gui)
    return parser


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 1
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
