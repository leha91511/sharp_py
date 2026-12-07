"""ONNX-детектор YOLOv5/v8/v11 (COCO) — порт Services/DetectorService.cs.

Сохраняем поведение оригинала:
 - размер входа берётся из метаданных модели (не жёстко 416);
 - letterbox вместо «растягивания» кадра (иначе боксы съезжают);
 - формат выходного тензора определяется автоматически (v8 [1,4+nc,N],
   v5 [1,N,5+nc], end2end [1,300,6]);
 - координаты возвращаются в пикселях ИСХОДНОГО кадра;
 - seg-модель даёт второй выход [1,32,mh,mw] и полигоны масок.

Дополнительно к C#-версии (иначе на реальных моделях «боксы не появляются»):
 - выход детекции выбирается по рангу тензора, а не «первый попавшийся»:
   у некоторых экспортов первым идёт proto-базис seg-ветки;
 - динамические оси ('batch', 'height', ...) в метаданных не считаются ошибкой —
   формат определяется по РЕАЛЬНЫМ размерностям полученного тензора.
"""
from __future__ import annotations

import math
import os
import sys
import threading
from typing import List, Optional, Tuple

import cv2
import numpy as np

from . import yolo
from .log import LogService
from .models import CocoClasses, Detection
from .roi import RoiPolicy
from .yolo import Letterbox, RectI, YoloOutputFormat


PIP_HINT = "onnxruntime"


class OnnxRuntimeMissing(RuntimeError):
    """onnxruntime не установлен в том интерпретаторе, которым запущен GridHound."""

    def __init__(self):
        self.interpreter = sys.executable or "python"
        self.command = f'"{self.interpreter}" -m pip install {PIP_HINT}'
        super().__init__(
            "onnxruntime не установлен для этого Python — без него инференса нет, "
            "боксов не будет.\n"
            f"Установка: {self.command}\n"
            "Затем перезапустите GridHound (проверка: python -m gridhound doctor)")


class DetectorService:
    """Обёртка над ONNX-сессией.

    Потоки. `run()` у onnxruntime можно звать из нескольких потоков сразу — сессия
    потокобезопасна, каждый вызов просто берёт свои буферы. Поэтому скан видео
    гонит кадры в несколько потоков (см. `scanner.scan_video`). Но внутренняя
    параллельность сессии (`intra_op_num_threads`) делит те же ядра, поэтому при
    N потоках её надо опускать примерно до «ядра / N», иначе потоки дерутся за
    процессор и суммарно становится только медленнее.
    """

    def __init__(self, model_path: str, log_service: Optional[LogService] = None,
                 intra_op_threads: Optional[int] = None):
        try:
            import onnxruntime as ort
        except ImportError as ex:  # самая частая причина «боксов нет»
            raise OnnxRuntimeMissing() from ex

        self._log = log_service
        self.model_path = model_path
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"Файл модели не найден: {model_path}")

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if intra_op_threads is None:
            intra_op_threads = max(1, (os.cpu_count() or 2) // 2)
        self.intra_op_threads = int(max(1, intra_op_threads))
        opts.intra_op_num_threads = self.intra_op_threads
        self._session = ort.InferenceSession(model_path, sess_options=opts,
                                             providers=["CPUExecutionProvider"])
        inputs = self._session.get_inputs()
        self._input_name = inputs[0].name

        # ---------------------------------------------------------- размер входа
        self._net_w = 640
        self._net_h = 640
        in_dims = yolo.normalize_dims(inputs[0].shape) or []
        if len(in_dims) == 4 and in_dims[2] > 0 and in_dims[3] > 0:
            self._net_h, self._net_w = in_dims[2], in_dims[3]
        elif self._log:
            self._log.info("Модель с динамическим размером входа — использую 640x640.")
        if self._log:
            self._log.info(f"Вход модели: {self._net_w}x{self._net_h}.")

        # ------------------------------------- какой выход считать детекциями
        outputs = self._session.get_outputs()
        self._det_out_name: Optional[str] = None
        self._proto_name: Optional[str] = None
        det_dims: Optional[List[int]] = None
        for out in outputs:
            dims = yolo.normalize_dims(out.shape) or []
            if len(dims) == 4 and dims[1] == 32:
                self._proto_name = out.name          # proto-базис seg-ветки
            elif len(dims) == 3 and self._det_out_name is None:
                self._det_out_name = out.name        # [1,4+nc,N] / [1,N,5+nc] / [1,300,6]
                det_dims = dims
        if self._det_out_name is None:
            # Нестандартный экспорт: пробуем первый выход, формат решит decode().
            self._det_out_name = outputs[0].name
            det_dims = yolo.normalize_dims(outputs[0].shape)

        self._out_format = yolo.detect_format(det_dims)
        shape = "[" + ",".join(str(d) for d in (det_dims or [])) + "]" if det_dims else "?"
        if self._log:
            if self._out_format == YoloOutputFormat.Transposed:
                self._log.info(f"Выход {shape} — YOLOv8/v11 (transpose).")
            elif self._out_format == YoloOutputFormat.RowMajor:
                self._log.info(f"Выход {shape} — YOLOv5 (anchors, row-major).")
            elif self._out_format == YoloOutputFormat.End2End:
                self._log.info(f"Выход {shape} — end-to-end (NMS внутри модели).")
            else:
                self._log.warn(
                    f"Формат выхода модели не распознан по метаданным ({shape}); "
                    "попробую по фактическому тензору при первом кадре.")

        # -------------------------------------------------------- seg-ветка
        self._is_seg = self._proto_name is not None
        self._seg_classes = 0
        if self._is_seg:
            if det_dims and len(det_dims) == 3 and det_dims[1] > 36:
                self._seg_classes = det_dims[1] - 36   # 4 + nc + 32
            else:
                self._seg_classes = 80
            if self._log:
                self._log.info(f"Сегментационная модель: выход "
                               f"[{self._seg_classes + 36} x ...] + proto {self._proto_name}.")

        self.BuildMasks = False
        self._stats_lock = threading.Lock()   # счётчики лога, не инференс
        self._frame_counter = 0
        self._first_run_done = False
        self._last_reported: Optional[str] = None
        self.on_error = None

    # ------------------------------------------------------------------ свойства
    @property
    def is_seg_model(self) -> bool:
        return self._is_seg

    IsSegModel = is_seg_model

    @property
    def net_size(self) -> Tuple[int, int]:
        return self._net_w, self._net_h

    @property
    def output_format(self) -> YoloOutputFormat:
        return self._out_format

    # -------------------------------------------------------------------- detect
    def detect(self, frame: np.ndarray, confidence_threshold: float = 0.45,
               nms_threshold: float = 0.45, input_is_rgb: bool = False) -> List[Detection]:
        """Детекция на кадре BGR. Возвращает боксы в координатах переданного кадра."""
        if frame is None or frame.size == 0:
            return []
        try:
            h, w = frame.shape[:2]
            # --- Letterbox-препроцессинг (как в ultralytics): масштаб + серые поля 114 ---
            scale = min(self._net_w / w, self._net_h / h)
            nw = max(1, int(round(w * scale)))
            nh = max(1, int(round(h * scale)))
            pad_x = (self._net_w - nw) // 2
            pad_y = (self._net_h - nh) // 2
            resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
            if pad_x == 0 and pad_y == 0:
                padded = resized
            else:
                padded = cv2.copyMakeBorder(resized, pad_y, self._net_h - nh - pad_y,
                                            pad_x, self._net_w - nw - pad_x,
                                            cv2.BORDER_CONSTANT, value=(114, 114, 114))
            rgb = padded if input_is_rgb else cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
            tensor = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]

            names = [self._det_out_name]
            want_proto = self._is_seg and self.BuildMasks and self._proto_name is not None
            if want_proto:
                names.append(self._proto_name)
            outputs = self._session.run(names, {self._input_name: tensor})

            out0 = np.asarray(outputs[0])
            dims = list(out0.shape)
            fmt = yolo.detect_format(dims)   # по фактическому тензору, а не по метаданным
            if fmt == YoloOutputFormat.Unsupported:
                self._report_once(
                    f"Формат выхода модели не распознан: {dims}. Поддерживаются "
                    "YOLOv5/v8/v11-экспорты ONNX ([1,4+nc,N], [1,N,5+nc], [1,300,6]); "
                    "YOLOv2 [1,425,13,13] не поддерживается — пересоберите модель: "
                    "yolo export model=yolov8n.pt format=onnx imgsz=640")
                return []
            self._out_format = fmt
            data = out0.ravel()

            proto = None
            proto_dims = None
            if want_proto and len(outputs) > 1:
                p = np.asarray(outputs[1])
                proto_dims = list(p.shape)
                proto = p.ravel()

            lb = Letterbox(scale, pad_x, pad_y)
            dets = yolo.decode(data, dims, w, h, lb, confidence_threshold, nms_threshold,
                               CocoClasses.get_class_name,
                               self._seg_classes if self._is_seg else 0)

            # полигоны масок: mask -> x4 линейно -> affine «анлиттербокс» в координаты кадра
            if want_proto and proto is not None and dets:
                try:
                    self._attach_mask_polygons(data, dims, proto, proto_dims, dets,
                                               scale, pad_x, pad_y, w, h)
                except Exception as mex:  # noqa: BLE001
                    if self._log:
                        self._log.warn(f"Маски пропущены: {mex}")

            self._log_periodic(len(dets), data.size)
            return dets
        except Exception as ex:  # noqa: BLE001
            if self.on_error:
                self.on_error("Ошибка инференса: " + str(ex))
            if self._log:
                self._log.error("Ошибка инференса: " + str(ex))
            return []

    Detect = detect

    def detect_with_roi(self, frame: np.ndarray, confidence: float, nms: float,
                        run_roi: bool) -> List[Detection]:
        """Один полный проход и, если запланировано, один проход по центральному кропу."""
        full = self.detect(frame, confidence, nms)
        if not run_roi or frame is None or frame.size == 0:
            return full
        h, w = frame.shape[:2]
        region = RoiPolicy.region(w, h)
        if region.Width <= 0 or region.Height <= 0:
            return full
        try:
            crop = frame[region.Y:region.Y + region.Height, region.X:region.X + region.Width]
            extra = self.detect(crop, confidence, nms)
            return RoiPolicy.merge(full, RoiPolicy.map_crop(extra, region, w, h), nms)
        except Exception as ex:  # noqa: BLE001
            if self._log:
                self._log.warn("ROI пропущен, оставлен полный кадр: " + str(ex))
            return full

    DetectWithRoi = detect_with_roi

    # ------------------------------------------------------------------- маски
    def _attach_mask_polygons(self, out0, dims0, proto, proto_dims, dets, scale,
                              pad_x, pad_y, fw, fh) -> None:
        mh, mw = proto_dims[2], proto_dims[3]
        net_size = self._net_w
        net_h = self._net_h
        if net_h % mh != 0 or net_size % mw != 0:
            net_h = mh * max(1, net_size // mw)  # страховка
        # affine: x_frame = (x_net - padX)/scale
        m23 = np.array([[1.0 / scale, 0, -pad_x / scale],
                        [0, 1.0 / scale, -pad_y / scale]], dtype=np.float64)
        for d in dets:
            if d.AnchorIdx < 0:
                continue
            nx0 = int(max(0, math.floor(d.X * scale))) + pad_x
            ny0 = int(max(0, math.floor(d.Y * scale))) + pad_y
            nx1 = min(net_size, int(math.ceil((d.X + d.Width) * scale))) + pad_x
            ny1 = min(net_h, int(math.ceil((d.Y + d.Height) * scale))) + pad_y
            mask = yolo.build_instance_mask(out0, dims0, proto, proto_dims, d.AnchorIdx,
                                            net_size, RectI(nx0, ny0, nx1, ny1))
            if mask.size == 0:
                continue
            m160 = mask.reshape(mh, mw).astype(np.float32)
            m640 = cv2.resize(m160, (net_size, net_h), interpolation=cv2.INTER_LINEAR)
            _, m640 = cv2.threshold(m640, 0.5, 255.0, cv2.THRESH_BINARY)
            m8 = m640.astype(np.uint8)
            frame_mask = cv2.warpAffine(m8, m23, (fw, fh), flags=cv2.INTER_NEAREST,
                                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            contours, _ = cv2.findContours(frame_mask, cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            big = max(contours, key=cv2.contourArea)
            big = cv2.approxPolyDP(big, 2.5, True)
            if len(big) >= 3:
                poly: List[float] = []
                for point in big.reshape(-1, 2):
                    poly.append(float(point[0]))
                    poly.append(float(point[1]))
                d.MaskPolygon = poly

    # ------------------------------------------------------------------- прочее
    def _log_periodic(self, det_count: int, out_len: int) -> None:
        with self._stats_lock:          # кадры идут из нескольких потоков
            self._periodic_locked(det_count, out_len)

    def _periodic_locked(self, det_count: int, out_len: int) -> None:
        self._frame_counter += 1
        if not self._first_run_done:
            self._first_run_done = True
            if self._log:
                self._log.info(f"Первый проход OK: боксов {det_count}, "
                               f"выходных значений {out_len}.")
        elif self._frame_counter % 30 == 0 and self._log:
            self._log.info(f"Кадр {self._frame_counter}: боксов {det_count}.")

    def _report_once(self, message: str) -> None:
        if self._last_reported == message:
            return
        self._last_reported = message
        if self.on_error:
            self.on_error(message)
        if self._log:
            self._log.warn(message)

    def close(self) -> None:
        self._session = None


def find_model(assets_dir: str) -> Optional[str]:
    """Найти .onnx в Assets: приоритет yolov8 -> yolo11 -> yolov5 -> yolo -> первая."""
    if not os.path.isdir(assets_dir):
        return None
    files = sorted(f for f in os.listdir(assets_dir) if f.lower().endswith(".onnx"))
    if not files:
        return None
    lower = {f: f.lower() for f in files}
    for key in ("yolov8", "yolo11", "yolov5", "yolo"):
        for f in files:
            if key in lower[f]:
                return os.path.join(assets_dir, f)
    return os.path.join(assets_dir, files[0])


def find_seg_model(assets_dir: str) -> Optional[str]:
    """Найти seg-модель: *seg*.onnx, приоритет yolov8."""
    if not os.path.isdir(assets_dir):
        return None
    files = sorted((f for f in os.listdir(assets_dir) if f.lower().endswith(".onnx")),
                   key=lambda f: (1 if "yolov8" in f.lower() else 0), reverse=True)
    for f in files:
        if "seg" in f.lower():
            return os.path.join(assets_dir, f)
    return None
