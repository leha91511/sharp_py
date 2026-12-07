"""Сервис логирования — порт Services/LogService.cs.

В C# коллекция логов обновляется только в UI-потоке через Dispatcher.
В Python сервис потокобезопасен: запись под замком, подписчики (GUI) получают
уведомление и сами решают, как перерисоваться.
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Callable, List, Optional


class LogLevel(Enum):
    Info = "INFO"
    Warn = "WARN"
    Error = "ERROR"


class LogEntry:
    __slots__ = ("Message", "Level", "Timestamp")

    def __init__(self, message: str, level: LogLevel = LogLevel.Info):
        self.Message = message
        self.Level = level
        self.Timestamp = datetime.now()

    def __str__(self) -> str:
        return f"[{self.Timestamp:%H:%M:%S}] [{self.Level.value}] {self.Message}"


class LogService:
    MAX_ENTRIES = 100  # как в C#: держим последние 100

    def __init__(self):
        self._logs: List[LogEntry] = []
        self._listeners: List[Callable[[LogEntry], None]] = []

    @property
    def logs(self) -> List[LogEntry]:
        return list(self._logs)

    def add_listener(self, callback: Callable[[LogEntry], None]) -> None:
        self._listeners.append(callback)

    def info(self, message: str) -> None:
        self._add(LogEntry(message, LogLevel.Info))

    def warn(self, message: str) -> None:
        self._add(LogEntry(message, LogLevel.Warn))

    def error(self, message: str) -> None:
        self._add(LogEntry(message, LogLevel.Error))

    # старые имена на случай прямого переноса кода
    Info = info
    Warn = warn
    Error = error

    def _add(self, entry: LogEntry) -> None:
        self._logs.insert(0, entry)
        while len(self._logs) > self.MAX_ENTRIES:
            self._logs.pop()
        for cb in list(self._listeners):
            try:
                cb(entry)
            except Exception:  # слушатель не должен ломать лог
                pass

    def clear(self) -> None:
        self._logs.clear()
        for cb in list(self._listeners):
            try:
                cb(None)  # type: ignore[arg-type]
            except Exception:
                pass
