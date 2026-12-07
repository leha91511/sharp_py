"""Сериализация результатов наблюдений — порт Services/ExportSerialization.cs.

CSV: разделитель «;», инвариантная локаль (точка), отдельные часы наблюдения.
JSON: source_seconds = null для фото (не «фальшивая полночь»).
"""
from __future__ import annotations

import json
import math
from datetime import datetime
from typing import Iterable, List


def source_time(seconds: float) -> str:
    """Секунды источника -> «HH:MM:SS.mmm» (часы не сворачиваются в сутки)."""
    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        return ""
    total_ms = int(round(seconds * 1000.0))
    hours, rem = divmod(total_ms, 3600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


SourceTime = source_time


def _cell(value: str) -> str:
    if any(ch in value for ch in (';', '"', '\r', '\n')):
        return '"' + value.replace('"', '""') + '"'
    return value


def _iso_roundtrip(ts: datetime) -> str:
    """Аналог .NET ``DateTime.ToString("O")``: 7 знаков после точки."""
    return f"{ts:%Y-%m-%dT%H:%M:%S}.{ts.microsecond:06d}0"


def to_csv(rows: Iterable) -> str:
    out = ["frame;time;class;confidence;x;y;width;height;track_id;selection_number;"
           "source_seconds;observed_at;analysis_mode"]
    for d in rows:
        ts = d.Timestamp or datetime.now()
        fields = [
            str(d.FrameIndex),
            source_time(d.SourceSeconds),
            _cell(d.ClassName or ""),
            f"{d.Confidence:.3f}",
            str(d.X), str(d.Y), str(d.Width), str(d.Height),
            "" if d.TrackId is None else str(d.TrackId),
            "" if d.SelectionNumber is None else str(d.SelectionNumber),
            f"{d.SourceSeconds:.6f}" if math.isfinite(d.SourceSeconds) else "",
            _iso_roundtrip(ts),
            "view_observations",
        ]
        out.append(";".join(fields))
    return "\r\n".join(out) + "\r\n"


def to_json(rows: Iterable) -> str:
    data: List[dict] = []
    for d in rows:
        ts = d.Timestamp or datetime.now()
        data.append({
            "frame": d.FrameIndex,
            "time": source_time(d.SourceSeconds),
            "cls": d.ClassName,
            "conf": round(float(d.Confidence), 3),
            "box": {"x": d.X, "y": d.Y, "w": d.Width, "h": d.Height},
            "selection_number": d.SelectionNumber,
            "track": d.TrackId,
            "source_seconds": (float(d.SourceSeconds)
                               if math.isfinite(d.SourceSeconds) else None),
            "observed_at": _iso_roundtrip(ts),
            "analysis_mode": "view_observations",
        })
    return json.dumps(data, indent=2, ensure_ascii=False)


class ExportSerialization:
    SourceTime = staticmethod(source_time)
    Csv = staticmethod(to_csv)
    Json = staticmethod(to_json)
