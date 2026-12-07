"""Графический интерфейс (tkinter) — визуальный аналог WPF-окна MainWindow.xaml.

Раскладка повторяет оригинал: слева SOURCES, в центре PREVIEW, справа настройки,
DETECTIONS и панель выбора; снизу RESULTS/LOG и мини-таймлайн; в шапке — статус,
разрешение и число активных треков. Тема — тот же «терминальный» чёрно-зелёный вид.

Контроллер (gridhound.controller.ApplicationController) не знает про tkinter: все
его уведомления идут через очередь, которую главный поток разбирает в after-петле.
"""
from __future__ import annotations

import io
import os
import threading
import time
import queue
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import List, Optional

from .controller import ApplicationController
from .log import LogLevel, LogService
from .preview_coords import PreviewCoordinates
from .selection import SelectionState

try:  # OpenCV уже есть в зависимостях (декод/масштаб превью)
    import cv2
    HAS_CV2 = True
except Exception:  # noqa: BLE001  pragma: no cover
    HAS_CV2 = False

try:  # PIL не обязателен: без него превью рисуется через tk.PhotoImage (PNG)
    from PIL import Image, ImageTk
    HAS_PIL = True
except Exception:  # noqa: BLE001  pragma: no cover
    HAS_PIL = False

BG = "#000000"
FG = "#FFFFFF"
FG_DIM = "#B0BEC5"
GREEN = "#00FF00"
ACCENT = "#DC143C"
FONT = ("Consolas", 10)
FONT_BOLD = ("Consolas", 10, "bold")
FONT_SMALL = ("Consolas", 9)


def timeline_playhead_x(frame: int, width: float, total: int) -> float:
    """Пиксель курсора кадра — как MiniTimeline.OnRender в C#: (N + 0.5) * ширина/кадров."""
    col = float(width) / float(max(1, total))
    return (max(0, min(total - 1, int(frame))) + 0.5) * col


def timeline_frame_from_x(x: float, width: float, total: int) -> int:
    """Пиксель полосы -> номер кадра (MainWindow.Timeline_MouseUp: round(x/w*(N-1)))."""
    if total <= 1 or width <= 0:
        return 0
    idx = int(round(float(x) / float(width) * (total - 1)))
    return max(0, min(total - 1, idx))


class GridHoundGUI:
    def __init__(self, root: tk.Tk, controller: ApplicationController):
        self.root = root
        self.c = controller
        self._queue: "queue.Queue" = queue.Queue()
        self._pil_full = None
        self._photo = None
        self._zoom = 1.0
        self._disp_rect = (0, 0, 0, 0)
        self._det_rows: List = []

        # Однотипные обновления (превью/состояние/список) схлопываются: важно последнее
        # состояние, а не каждое. Иначе на тяжёлом видео очередь UI растёт и картинка
        # «провисает» тем сильнее, чем дольше идёт прогон.
        self._pending_keys: "set" = set()
        self._pending_lock = threading.Lock()
        self.c.dispatcher = self._post
        self.c.on_preview = self._render_preview
        self.c.on_detections = self._refresh_detections
        self.c.on_state = self._refresh_state
        self.c.on_log = self._refresh_log
        self.c.on_timeline = self._refresh_timeline

        self._build_ui()
        self._refresh_state()
        self._refresh_log()
        self.root.after(30, self._drain)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ==================================================================== очередь
    @staticmethod
    def _callback_key(fn):
        """Ключ «тип обновления»: у bound-методов — владелец + имя функции."""
        owner = getattr(fn, "__self__", None)
        func = getattr(fn, "__func__", None)
        if owner is not None and func is not None:
            return (id(owner), getattr(func, "__name__", ""))
        return None

    def _post(self, fn) -> None:
        key = self._callback_key(fn)
        if key is not None:
            with self._pending_lock:
                if key in self._pending_keys:
                    return          # такое обновление уже ждёт в очереди
                self._pending_keys.add(key)
        self._queue.put(fn)

    def _drain(self) -> None:
        # Ограничиваем работу за такт, чтобы интерфейс не залипал на разборе очереди.
        budget = 6
        while budget > 0:
            try:
                fn = self._queue.get_nowait()
            except queue.Empty:
                break
            budget -= 1
            key = self._callback_key(fn)
            if key is not None:
                with self._pending_lock:
                    self._pending_keys.discard(key)
            try:
                fn()
            except Exception as ex:  # noqa: BLE001
                self.c.log.error(f"UI: {ex}")
        self.root.after(16, self._drain)

    # ======================================================================= UI
    def _btn(self, parent, text, command, **kw):
        b = tk.Button(parent, text=text, command=command, bg=BG, fg=FG, font=FONT_SMALL,
                      activebackground=GREEN, activeforeground=BG, relief="flat",
                      highlightbackground="#444444", highlightthickness=1, padx=6, pady=2, **kw)
        return b

    def _build_ui(self) -> None:
        self.root.title("GridHound (Python)")
        self.root.configure(bg=BG)
        self.root.geometry("1400x900")

        header = tk.Frame(self.root, bg=BG, height=34)
        header.grid(row=0, column=0, sticky="ew")
        header.grid_propagate(False)
        tk.Label(header, text="GRIDHOUND", bg=BG, fg=FG, font=("Consolas", 14, "bold")
                 ).pack(side="left", padx=12)
        self.lbl_status = tk.Label(header, text="Ready", bg=BG, fg=GREEN, font=FONT)
        self.lbl_status.pack(side="left", padx=12)
        self.lbl_res = tk.Label(header, text="-", bg=BG, fg=FG, font=FONT)
        self.lbl_res.pack(side="right", padx=12)
        self.lbl_tracks = tk.Label(header, text="Active Tracks: 0", bg=BG, fg=GREEN, font=FONT)
        self.lbl_tracks.pack(side="right", padx=12)
        tk.Frame(self.root, bg=FG, height=1).grid(row=1, column=0, sticky="ew")

        # ------------------------------------------------------------- транспорт
        toolbar = tk.Frame(self.root, bg="#111111")
        toolbar.grid(row=2, column=0, sticky="ew")
        self._btn(toolbar, "PLAY", self.c.play).pack(side="left", padx=2, pady=2)
        self._btn(toolbar, "PAUSE", self.c.pause).pack(side="left", padx=2)
        self._btn(toolbar, "STOP", self.c.stop).pack(side="left", padx=2)
        tk.Label(toolbar, text=" | ", bg="#111111", fg=FG).pack(side="left")
        self._btn(toolbar, "MARK FRAME", self.c.mark_current_frame).pack(side="left", padx=2)
        self._btn(toolbar, "CLEAR MARKS", self.c.clear_export_marks).pack(side="left", padx=2)
        self.lbl_marks = tk.Label(toolbar, text="", bg="#111111", fg=FG_DIM, font=FONT_SMALL)
        self.lbl_marks.pack(side="left", padx=8)
        self._btn(toolbar, "CSV", self._export_csv).pack(side="right", padx=2)
        self._btn(toolbar, "JSON", self._export_json).pack(side="right", padx=2)
        self._btn(toolbar, "FRAMES", self._export_frames).pack(side="right", padx=2)
        self._btn(toolbar, "VIDEO", self._export_video).pack(side="right", padx=2)
        # ---- предварительный поиск объектов (отдельный процесс) + режим точности
        self.btn_scan = self._btn(toolbar, "НАЙТИ ОБЪЕКТЫ", self._start_scan)
        self.btn_scan.pack(side="right", padx=(2, 10))
        self.lbl_scan = tk.Label(toolbar, text="", bg="#111111", fg="#FFC107",
                                 font=FONT_SMALL)
        self.lbl_scan.pack(side="right", padx=8)

        main = tk.Frame(self.root, bg=BG)
        main.grid(row=3, column=0, sticky="nsew")
        self.root.grid_rowconfigure(3, weight=3)
        self.root.grid_columnconfigure(0, weight=1)
        main.grid_columnconfigure(1, weight=1)
        main.grid_rowconfigure(0, weight=1)

        # ---------------------------------------------------------------- SOURCES
        left = tk.LabelFrame(main, text="SOURCES", bg=BG, fg=FG, font=FONT_BOLD,
                             highlightbackground=FG, highlightthickness=1)
        left.grid(row=0, column=0, sticky="nsw", padx=4, pady=4)
        left.configure(width=240)
        left.grid_propagate(False)
        tk.Label(left, text="IMAGES", bg=BG, fg=FG, font=FONT_BOLD).pack(anchor="w", padx=6)
        self.lst_images = tk.Listbox(left, bg=BG, fg=FG, font=FONT_SMALL, height=8,
                                     selectbackground=GREEN, selectforeground=BG,
                                     highlightthickness=0, activestyle="none")
        self.lst_images.pack(fill="x", padx=4)
        self.lst_images.bind("<<ListboxSelect>>", lambda e: self._on_source_pick("image"))
        tk.Label(left, text="VIDEOS", bg=BG, fg=FG, font=FONT_BOLD).pack(anchor="w", padx=6,
                                                                        pady=(8, 0))
        self.lst_videos = tk.Listbox(left, bg=BG, fg=FG_DIM, font=FONT_SMALL, height=12,
                                     selectbackground=GREEN, selectforeground=BG,
                                     highlightthickness=0, activestyle="none")
        self.lst_videos.pack(fill="both", expand=True, padx=4)
        self.lst_videos.bind("<<ListboxSelect>>", lambda e: self._on_source_pick("video"))
        buttons = tk.Frame(left, bg=BG)
        buttons.pack(fill="x", padx=4, pady=6)
        self._btn(buttons, "+ Image", self._add_image).pack(side="left")
        self._btn(buttons, "+ Video", self._add_video).pack(side="left", padx=4)
        self._btn(left, "Remove", self._remove_source).pack(fill="x", padx=4, pady=(0, 6))

        # ---------------------------------------------------------------- PREVIEW
        center = tk.Frame(main, bg=BG, highlightbackground=FG, highlightthickness=1)
        center.grid(row=0, column=1, sticky="nsew", padx=4, pady=4)
        tk.Label(center, text="PREVIEW", bg=BG, fg=FG, font=FONT_BOLD).pack(anchor="w", padx=6)
        self.canvas = tk.Canvas(center, bg=BG, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=4, pady=4)
        self.canvas.bind("<Configure>", lambda e: self._render_preview())
        self.canvas.bind("<Button-1>", self._on_canvas_click)
        self.canvas.bind("<Double-Button-1>", lambda e: self._set_zoom(1.0))
        self.canvas.bind("<MouseWheel>", self._on_wheel)
        self.canvas.bind("<Button-4>", lambda e: self._set_zoom(self._zoom * 1.15))
        self.canvas.bind("<Button-5>", lambda e: self._set_zoom(self._zoom / 1.15))
        self.lbl_zoom = tk.Label(center, text="", bg=BG, fg=GREEN, font=FONT_SMALL)
        self.lbl_zoom.place(relx=1.0, y=20, anchor="ne", x=-10)
        self.lbl_hint = tk.Label(center, text="[No source] · колесо мыши — зум, двойной клик — "
                                             "вписать, Ctrl+клик — добавить к выбору",
                                 bg=BG, fg=FG_DIM, font=FONT_SMALL)
        self.lbl_hint.place(relx=0.5, rely=0.5, anchor="center")

        # баннер диагностики: нет модели / нестандартный выход / прочие предупреждения
        self.lbl_warning = tk.Label(center, text="", bg="#3A0000", fg="#FF8A80",
                                    font=FONT_SMALL, justify="left", anchor="w",
                                    wraplength=760, padx=6, pady=3, cursor="hand2")
        self.lbl_warning.bind("<Button-1>", lambda _e: self._show_warning_details())

        # ПОД ВИДЕО: полоса кадров (порт MiniTimeline) — «шипы» детекций, янтарный
        # курсор текущего кадра, счётчик fN/M. Тянется мышью = перемотка.
        self.tl_frame = tk.Frame(center, bg="#050505")
        self.tl_frame.pack(fill="x", padx=4, pady=(0, 4), side="bottom")
        self.tl = tk.Canvas(self.tl_frame, bg="#0A0A0A", height=26, highlightthickness=1,
                            highlightbackground="#333333", cursor="hand2")
        self.tl.pack(side="left", fill="both", expand=True)
        self.lbl_frame = tk.Label(self.tl_frame, text="f-/0", bg="#050505", fg="#FFC107",
                                  font=FONT_SMALL, width=13, anchor="e")
        self.lbl_frame.pack(side="right", padx=(6, 2))
        # Ширина полосы на момент <Configure> ещё старая — перерисовываем после
        # того, как Tk разложит виджеты, иначе курсор рисуется «не до края».
        self.tl.bind("<Configure>", lambda e: self.tl.after_idle(
            lambda: self._refresh_timeline(force=True)))
        self.tl.configure(takefocus=True)
        self.tl.bind("<Button-1>", self._timeline_press)
        self.tl.bind("<B1-Motion>", self._timeline_drag)
        self.tl.bind("<Left>", lambda _e: self._timeline_step(-1))
        self.tl.bind("<Right>", lambda _e: self._timeline_step(1))
        self.tl.bind("<ButtonRelease-1>", self._timeline_release)
        self._scrubbing = False
        self._scrub_frame = 0
        self._tl_sig = None          # (ширина, высота, кадров) — когда полосу перерисовать
        self._tl_head = None         # id линии-курсора: двигаем, а не пересоздаём
        self._tl_hits_counts = []    # сколько «шипов» уже нарисовано по кадрам
        self._scrub_resume = False

        # ------------------------------------------------------------------ RIGHT
        right = tk.Frame(main, bg=BG)
        right.grid(row=0, column=2, sticky="nse", padx=4, pady=4)
        right.configure(width=330)
        right.grid_propagate(False)

        settings = tk.LabelFrame(right, text="CONTROLS", bg=BG, fg=FG, font=FONT_BOLD,
                                 highlightbackground=FG, highlightthickness=1)
        settings.pack(fill="x")
        self.var_conf = tk.DoubleVar(value=self.c.confidence_threshold)
        self.var_nms = tk.DoubleVar(value=self.c.nms_threshold)
        self._slider(settings, "Confidence", self.var_conf, 0.05, 0.95, self._on_conf)
        self._slider(settings, "NMS", self.var_nms, 0.05, 0.95, self._on_nms)

        self.var_person = tk.BooleanVar(value=self.c.filter_person_only)
        self.var_track = tk.BooleanVar(value=self.c.enable_tracking)
        self.var_roi = tk.BooleanVar(value=self.c.enable_roi)
        self.var_roi_every = tk.BooleanVar(value=self.c.roi_every_frame)
        self.var_active = tk.BooleanVar(value=self.c.active_reacquisition)
        self.var_pause_corr = tk.BooleanVar(value=self.c.pause_on_correction)
        self.var_auto_corr = tk.BooleanVar(value=self.c.auto_request_correction)
        self.var_exact = tk.BooleanVar(value=self.c.exact_frames)
        checks = tk.Frame(settings, bg=BG)
        checks.pack(fill="x", padx=6, pady=4)
        for text, var, cmd in (
                ("Person only", self.var_person, lambda: self.c.set_person_only(self.var_person.get())),
                ("Tracking (SORT)", self.var_track, lambda: self.c.set_tracking(self.var_track.get())),
                ("ROI (центр. кроп)", self.var_roi, lambda: self.c.set_roi(self.var_roi.get())),
                ("ROI каждый кадр", self.var_roi_every,
                 lambda: self.c.set_roi_every_frame(self.var_roi_every.get())),
                ("Активный ре-захват", self.var_active,
                 lambda: setattr(self.c, "active_reacquisition", self.var_active.get())),
                ("Пауза при уточнении", self.var_pause_corr,
                 lambda: setattr(self.c, "pause_on_correction", self.var_pause_corr.get())),
                ("Авто-запрос уточнения", self.var_auto_corr,
                 lambda: setattr(self.c, "auto_request_correction", self.var_auto_corr.get())),
                ("Exact frames (каждый кадр)", self.var_exact,
                 lambda: self.c.set_exact_frames(self.var_exact.get()))):
            tk.Checkbutton(checks, text=text, variable=var, command=cmd, bg=BG, fg=FG,
                           font=FONT_SMALL, selectcolor=BG, activebackground=BG,
                           activeforeground=GREEN, highlightthickness=0, anchor="w"
                           ).pack(fill="x")

        model_row = tk.Frame(settings, bg=BG)
        model_row.pack(fill="x", padx=6, pady=(0, 2))
        self._btn(model_row, "Модель…", self._pick_model).pack(side="left")
        self.lbl_model = tk.Label(model_row, text="", bg=BG, fg=FG_DIM, font=FONT_SMALL,
                                  anchor="w")
        self.lbl_model.pack(side="left", padx=6, fill="x", expand=True)

        hl = tk.Frame(settings, bg=BG)
        hl.pack(fill="x", padx=6, pady=(0, 6))
        tk.Label(hl, text="Highlight:", bg=BG, fg=FG, font=FONT_SMALL).pack(side="left")
        self.var_highlight = tk.StringVar(
            value=["боксы", "контур", "боксы+контур", "маска+контур"][
                int(self.c.highlight_mode_index)])
        combo = ttk.Combobox(hl, textvariable=self.var_highlight, state="readonly", width=18,
                             values=["боксы", "контур", "боксы+контур", "маска+контур"])
        combo.pack(side="left", padx=6)
        combo.bind("<<ComboboxSelected>>", lambda e: self.c.set_highlight_mode(
            ["боксы", "контур", "боксы+контур", "маска+контур"].index(self.var_highlight.get())))

        resbox = tk.LabelFrame(right, text="RESULT", bg=BG, fg=FG, font=FONT_BOLD,
                               highlightbackground=FG, highlightthickness=1)
        resbox.pack(fill="both", expand=True)
        rhead = tk.Frame(resbox, bg=BG)
        rhead.pack(fill="x", padx=6, pady=(2, 0))
        self.lbl_result = tk.Label(rhead, text="объектов: 0", bg=BG, fg=GREEN,
                                   font=FONT_SMALL, anchor="w")
        self.lbl_result.pack(side="left")
        self._btn(rhead, "снять галочки", self.c.clear_result_checks).pack(side="right")
        rbody = tk.Frame(resbox, bg=BG)
        rbody.pack(fill="both", expand=True, padx=4, pady=4)
        rscroll = tk.Scrollbar(rbody, orient="vertical")
        self.lst_result = tk.Listbox(rbody, bg=BG, fg=FG, font=FONT_SMALL, height=10,
                                     selectbackground="#1B5E20", selectforeground=FG,
                                     highlightthickness=0, activestyle="none",
                                     yscrollcommand=rscroll.set)
        rscroll.config(command=self.lst_result.yview)
        rscroll.pack(side="right", fill="y")
        self.lst_result.pack(side="left", fill="both", expand=True)
        self.lst_result.bind("<Button-1>", self._on_result_click)
        tk.Label(resbox, text="☐ — показывать только его · строка — к его кадру",
                 bg=BG, fg=FG_DIM, font=FONT_SMALL[:-1]).pack(padx=4, pady=(0, 4))
        self._result_rows: list = []

        detbox = tk.LabelFrame(right, text="DETECTIONS", bg=BG, fg=FG, font=FONT_BOLD,
                               highlightbackground=FG, highlightthickness=1)
        detbox.pack(fill="both", expand=True, pady=6)
        self.lst_detections = tk.Listbox(detbox, bg=BG, fg=FG, font=FONT_SMALL,
                                         selectbackground="#1A237E", selectforeground=FG,
                                         highlightthickness=0, activestyle="none")
        self.lst_detections.pack(fill="both", expand=True, padx=4, pady=4)
        self.lst_detections.bind("<Double-Button-1>", self._toggle_detection_selection)
        tk.Label(detbox, text="двойной клик — галочка этого объекта в RESULT",
                 bg=BG, fg=FG_DIM, font=FONT_SMALL[:-1]).pack(padx=4, pady=(0, 4))

        # -------------------------------------------------------- низ: результаты
        bottom = tk.Frame(self.root, bg=BG)
        bottom.grid(row=4, column=0, sticky="nsew")
        self.root.grid_rowconfigure(4, weight=1)
        notebook = ttk.Notebook(bottom)
        notebook.pack(fill="both", expand=True, padx=4, pady=4)
        results = tk.Frame(notebook, bg=BG)
        self.lst_results = tk.Listbox(results, bg=BG, fg=FG, font=FONT_SMALL,
                                      selectbackground="#1A237E", selectforeground=FG,
                                      highlightthickness=0, activestyle="none")
        self.lst_results.pack(fill="both", expand=True)
        self.lst_results.bind("<<ListboxSelect>>", self._on_result_pick)
        notebook.add(results, text="HISTORY")
        logf = tk.Frame(notebook, bg=BG)
        self.txt_log = tk.Text(logf, bg=BG, fg=FG, font=FONT_SMALL, height=8,
                               insertbackground=FG, highlightthickness=0, wrap="none")
        self.txt_log.pack(fill="both", expand=True)
        self.txt_log.tag_configure("Info", foreground=FG)
        self.txt_log.tag_configure("Warn", foreground="#FFB300")
        self.txt_log.tag_configure("Error", foreground="#FF5252")
        notebook.add(logf, text="LOG")
        self._notebook = notebook

        self.lbl_bottom = tk.Label(self.root, text="", bg="#333333", fg=FG, font=FONT_SMALL,
                                   anchor="w")
        self.lbl_bottom.grid(row=5, column=0, sticky="ew")

        self.root.bind("<Escape>", lambda e: self.c.clear_selection())
        self.root.bind("<space>", lambda e: self.c.pause())

    def _slider(self, parent, label, var, lo, hi, command):
        frame = tk.Frame(parent, bg=BG)
        frame.pack(fill="x", padx=6, pady=2)
        tk.Label(frame, text=label, bg=BG, fg=FG, font=FONT_SMALL, width=11, anchor="w"
                 ).pack(side="left")
        value = tk.Label(frame, text=f"{var.get():.2f}", bg=BG, fg=GREEN, font=FONT_SMALL,
                         width=5)
        value.pack(side="right")

        def on_change(raw):
            v = float(raw)
            value.config(text=f"{v:.2f}")
            command(v)

        scale = tk.Scale(frame, variable=var, from_=lo, to=hi, resolution=0.05,
                         orient="horizontal", showvalue=False, bg=BG, fg=FG,
                         troughcolor="#222222", highlightthickness=0, command=on_change)
        scale.pack(side="left", fill="x", expand=True)

    # ================================================================== источники
    def _add_image(self) -> None:
        paths = filedialog.askopenfilenames(
            title="Добавить изображения",
            filetypes=[("Image", "*.jpg *.jpeg *.png *.bmp *.tiff"), ("All", "*.*")])
        for p in paths:
            self.c.add_source(p)
        self._refresh_sources()

    def _add_video(self) -> None:
        p = filedialog.askopenfilename(
            title="Добавить видео",
            filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv *.flv *.wmv"), ("All", "*.*")])
        if p:
            self.c.add_source(p)
            self._refresh_sources()

    def _remove_source(self) -> None:
        self.c.remove_source(self.c.selected_source)
        self._refresh_sources()

    def _on_source_pick(self, which: str) -> None:
        lst = self.lst_images if which == "image" else self.lst_videos
        other = self.lst_videos if which == "image" else self.lst_images
        sel = lst.curselection()
        if not sel:
            return
        other.selection_clear(0, "end")
        items = self.c.images if which == "image" else self.c.videos
        idx = sel[0]
        if 0 <= idx < len(items):
            self.c.select_source(items[idx])
            self._refresh_sources()

    def _refresh_sources(self) -> None:
        for lst, items in ((self.lst_images, self.c.images), (self.lst_videos, self.c.videos)):
            lst.delete(0, "end")
            for item in items:
                lst.insert("end", item.FileName)
            if self.c.selected_source in items:
                lst.selection_set(items.index(self.c.selected_source))

    # ==================================================================== превью
    def _render_preview(self) -> None:
        started = time.perf_counter()
        try:
            self._render_preview_inner()
        except Exception as ex:  # noqa: BLE001
            # Ошибка в колбэке Tk не должна «замораживать» превью на последнем кадре.
            if not getattr(self, "_preview_error_reported", False):
                self._preview_error_reported = True
                self.c.log.error(f"Превью не рисуется: {ex}")
        finally:
            # цена отрисовки в UI-потоке: если растёт к середине ролика — виноват UI
            self.c.profile.add("preview", (time.perf_counter() - started) * 1000.0)

    def _render_preview_inner(self) -> None:
        data = self.c.preview_png
        if not data:
            self.canvas.delete("all")
            self.lbl_hint.place(relx=0.5, rely=0.5, anchor="center")
            return
        self.lbl_hint.place_forget()
        cw = max(1, self.canvas.winfo_width())
        ch = max(1, self.canvas.winfo_height())
        iw, ih = self.c.preview_size
        if iw <= 0 or ih <= 0:
            return
        fit = min(cw / iw, ch / ih)
        scale = fit * self._zoom
        dw, dh = max(1, int(iw * scale)), max(1, int(ih * scale))
        ox, oy = (cw - dw) // 2, (ch - dh) // 2
        self._disp_rect = (ox, oy, dw, dh)
        self.lbl_zoom.config(text=f"{int(self._zoom * 100)}%")

        photo = self._photo_from_frame(dw, dh)
        if photo is not None:
            self._photo = photo
        elif HAS_PIL:
            image = Image.open(io.BytesIO(data))
            resized = image.resize((dw, dh), Image.BILINEAR)
            self._photo = ImageTk.PhotoImage(resized)
        else:  # pragma: no cover - без PIL масштабирование только целочисленное
            photo = tk.PhotoImage(data=data)
            factor = max(1, int(round(iw / dw))) if dw > 0 else 1
            self._photo = photo.subsample(factor, factor) if factor > 1 else photo
        self.canvas.delete("all")
        self.canvas.create_image(ox, oy, anchor="nw", image=self._photo)

    def _photo_from_frame(self, dw: int, dh: int):
        """Быстрый путь: готовый кадр превью -> PhotoImage без JPEG-круга.

        Если PIL не умеет такой массив (старые версии падают на массивах с
        обратным шагом) или что-то иное пошло не так — возвращаем None, и
        вызывающий рисует прежним путём через PNG. Молча ломать превью нельзя:
        исключение в колбэке Tk оставляет на экране последний кадр.
        """
        rgb = getattr(self.c, "preview_rgb", None)
        if not (HAS_PIL and HAS_CV2 and rgb is not None and getattr(rgb, "size", 0)):
            return None
        try:
            scaled = cv2.resize(rgb, (dw, dh), interpolation=cv2.INTER_LINEAR)
            # cvtColor, а не срез [:, :, ::-1]: результат непрерывный в памяти,
            # его принимает любая версия Pillow.
            return ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(scaled, cv2.COLOR_BGR2RGB)))
        except Exception as ex:  # noqa: BLE001
            self._fast_preview_ok = False
            self._note_preview_fallback(ex)
            return None

    def _note_preview_fallback(self, ex: Exception) -> None:
        if getattr(self, "_fast_preview_reported", False):
            return
        self._fast_preview_reported = True
        try:
            self.c.log.warn(f"Быстрый рендер превью недоступен ({ex}) — рисую как раньше")
        except Exception:  # noqa: BLE001
            pass

    def _set_zoom(self, value: float) -> None:
        self._zoom = max(0.25, min(8.0, value))
        self._sync_preview_quality()
        self._render_preview()

    def _sync_preview_quality(self) -> None:
        """Подобрать разрешение превью под экран: при зуме нужен кадр подробнее.

        Обычно превью рисуется в 1280 px по длинной стороне (быстро), но при
        увеличении кадр перерисовывается из кэша в большем разрешении.
        """
        cw = max(1, self.canvas.winfo_width())
        ch = max(1, self.canvas.winfo_height())
        need = int(max(cw, ch) * self._zoom * 1.3)
        side = max(1280, min(3840, need))
        if side != self.c.preview_max_side:
            self.c.preview_max_side = side
            self.c.refresh_current_frame()

    def _on_wheel(self, event) -> None:
        self._set_zoom(self._zoom * (1.15 if event.delta > 0 else 1 / 1.15))

    def _on_canvas_click(self, event) -> None:
        if not self.c.select_mode and self.c._correction_target <= 0:  # noqa: SLF001
            return
        ox, oy, dw, dh = self._disp_rect
        if dw <= 0 or dh <= 0:
            return
        additive = bool(event.state & 0x0004)  # Ctrl
        iw, ih = self.c.preview_size
        # координаты дисплея -> пиксели источника (как PreviewCoordinates, но с зумом)
        ok, sx, sy = PreviewCoordinates.try_map_uniform(event.x - ox, event.y - oy,
                                                        dw, dh, iw, ih)
        if not ok:
            return
        self.c.select_at(sx, sy, additive)

    # ================================================================ DETECTIONS
    def _refresh_detections(self) -> None:
        """DETECTIONS — только объекты текущего кадра, с номерами из RESULT."""
        c = self.c
        self._det_rows = list(c.detections)
        self.lst_detections.delete(0, "end")
        for d in self._det_rows:
            self.lst_detections.insert("end", c.result_display_line(d))

    def _toggle_detection_selection(self, _event=None) -> None:
        """Двойной клик по строке DETECTIONS = галочка этого объекта в RESULT."""
        sel = self.lst_detections.curselection()
        if not sel or sel[0] >= len(self._det_rows):
            return
        self.c.toggle_result_object(getattr(self._det_rows[sel[0]], "TrackId", None))

    def _on_result_click(self, event) -> None:
        """RESULT: клик по «☐» — показывать только его, клик по строке — к кадру."""
        idx = self.lst_result.nearest(event.y)
        if idx < 0 or idx >= len(getattr(self, "_result_rows", [])):
            return
        obj = self._result_rows[idx]
        box = self.lst_result.bbox(idx)
        left = box[0] if box else 0
        if event.x - left <= 18:
            self.c.toggle_result_object(obj.TrackId)
        else:
            self.c.jump_to_result_object(obj.Number)

    def _refresh_result(self, force: bool = False) -> None:
        """Полный список объектов ролика: номер, класс, сколько кадров, галочка.

        Перестраиваем только когда список реально изменился (ревизия в контроллере):
        на длинном ролике объектов сотни, дёргать listbox каждый кадр незачем.
        """
        c = self.c
        rows = list(c.result_objects)
        revision = getattr(c, "_result_revision", 0)
        if not force and revision == getattr(self, "_result_revision", None):
            return
        self._result_revision = revision
        self._result_rows = rows
        self.lst_result.delete(0, "end")
        for obj in rows:
            self.lst_result.insert("end", obj.display_line)
        checked = sum(1 for o in rows if o.IsChecked)
        text = f"объектов: {len(rows)}"
        if checked:
            text += f" · отмечено: {checked}"
        garbage = int(getattr(c, "scan_garbage", 0) or 0)
        if garbage:
            # сборщик мусора поиска: одиночные случайные попадания выброшены
            text += f" · убрано мусора: {garbage}"
        self.lbl_result.config(text=text)

    def _show_warning_details(self) -> None:
        """Клик по баннеру: полный текст + готовая команда (и сразу в буфер обмена)."""
        c = self.c
        if not c.warning_text:
            return
        text = c.warning_text
        if c.warning_detail:
            text += "\n\n" + c.warning_detail
            try:
                self.root.clipboard_clear()
                self.root.clipboard_append(c.warning_detail)
                text += "\n\n(команда скопирована в буфер обмена)"
            except tk.TclError:
                pass
        messagebox.showinfo("Диагностика модели", text, parent=self.root)

    # ------------------------------------------------- предварительный поиск объектов
    def _refresh_scan_widgets(self) -> None:
        running = self.c.scan_state == "running"
        self.btn_scan.config(text="ОТМЕНИТЬ ПОИСК" if running else "НАЙТИ ОБЪЕКТЫ",
                             fg="#FF8A80" if running else FG)
        text = self.c.scan_text
        if len(text) > 44:
            text = text[:43] + "…"
        self.lbl_scan.config(text=text)

    def _start_scan(self) -> None:
        if self.c.scan_state == "running":
            self.c.cancel_scan()
        else:
            if not self.c.can_scan():
                messagebox.showinfo(
                    "Поиск объектов",
                    "Выберите видео в SOURCES и загрузите модель .onnx — тогда можно "
                    "посчитать объекты заранее (отдельным процессом).",
                    parent=self.root)
            else:
                # PLAY считает на ходу (быстрый путь), кнопка — сложный поиск:
                # тайлы с наложением, отдельным процессом, по всему ролику
                self.c.start_scan(accuracy=True)
        self._refresh_scan_widgets()

    # ==================================================================== состояние
    def _refresh_state(self) -> None:
        c = self.c
        self.lbl_status.config(text=c.status_text)
        self.lbl_res.config(text=c.resolution)
        self.lbl_tracks.config(text=f"Active Tracks: {c.active_tracks_count}")
        self.lbl_marks.config(text=c.export_marks_text)
        boxes = f"боксов: {c.last_detection_count}"
        if c.last_detection_count and c.drawn_count != c.last_detection_count:
            boxes += f" (показано {c.drawn_count} — включена галочка в RESULT)"
        self.lbl_bottom.config(text=f"{c.tracking_info} · кадр {c.current_frame_index}"
                                    f" · {boxes}"
                                    f" · в RESULT отмечено: {sum(1 for o in c.result_objects if o.IsChecked)}"
                                    f" · ROI: {'ON' if c.enable_roi else 'OFF'}"
                                    f" · {c.model_status}")
        self.lbl_model.config(text=c.model_status)
        self._refresh_scan_widgets()
        if c.warning_text:
            hint = "  [подробнее]"
            self.lbl_warning.config(text="⚠ " + c.warning_text + (hint if c.warning_detail else ""))
            self.lbl_warning.pack(fill="x", padx=4, pady=(0, 4), before=self.tl_frame)
        else:
            self.lbl_warning.pack_forget()
        self._refresh_timeline()
        self.var_highlight.set(["боксы", "контур", "боксы+контур", "маска+контур"][
            max(0, min(3, int(c.highlight_mode_index)))])
        self.var_person.set(c.filter_person_only)
        self.var_track.set(c.enable_tracking)
        self.var_roi.set(c.enable_roi)
        self.var_roi_every.set(c.roi_every_frame)
        self.var_active.set(c.active_reacquisition)
        self._refresh_sources()
        self._refresh_detections()
        self._refresh_result()
        self._refresh_results()

    def _refresh_results(self) -> None:
        rows = self.c.session_detections[-500:]
        if getattr(self, "_results_count", None) == len(rows) and rows and \
                getattr(self, "_results_last", None) is rows[-1]:
            return
        self._results_count = len(rows)
        self._results_last = rows[-1] if rows else None
        self.lst_results.delete(0, "end")
        for d in rows:
            self.lst_results.insert("end", d.session_line)
        if rows:
            self.lst_results.see("end")

    def _on_result_pick(self, _event=None) -> None:
        sel = self.lst_results.curselection()
        if not sel:
            return
        rows = self.c.session_detections[-500:]
        idx = sel[0]
        if 0 <= idx < len(rows):
            d = rows[idx]
            self.c.jump_to_frame(d.FrameIndex, f"RESULTS: {d.ClassName}")

    def _refresh_log(self) -> None:
        entries = self.c.log.logs
        self.txt_log.delete("1.0", "end")
        for entry in entries:
            if entry is None:
                continue
            self.txt_log.insert("end", str(entry) + "\n", entry.Level.value.capitalize())

    # ==================================================================== таймлайн
    def _timeline_total(self) -> int:
        """Длина полосы: сколько заявлено контейнером и до чего реально дошли."""
        c = self.c
        return max(c.timeline_frame_count, c.max_frame_seen + 1, 1)

    def _playhead_x(self, frame: int, width: int, total: int) -> float:
        return timeline_playhead_x(frame, width, total)

    def _refresh_timeline(self, force: bool = False) -> None:
        """Полоса кадров: «шипы» детекций рисуются один раз, ходит только курсор.

        Раньше полоса полностью перерисовывалась на каждое обновление состояния —
        на длинном видео это сотни canvas-объектов несколько раз за кадр.
        """
        c = self.c
        width = max(1, self.tl.winfo_width())
        height = max(1, self.tl.winfo_height())
        total = self._timeline_total()
        enabled = c.has_timeline or (c.selected_source is not None and
                                    getattr(c.selected_source, "is_video", False))
        self.lbl_frame.config(text=f"f{c.current_frame_index}/{total}" if enabled else "f-/0")
        if not enabled:
            if force or self._tl_sig != ("empty",):
                self.tl.delete("all")
                self.tl.create_text(6, height // 2, anchor="w", fill="#555555",
                                    text="[полоса кадров появится при открытии видео]",
                                    font=FONT_SMALL)
                self._tl_sig = ("empty",)
                self._tl_head = None
                self._tl_hits_counts = []
            return

        hits = c.timeline_hits or []
        sig = (width, height, total)
        if force or sig != self._tl_sig:
            self.tl.delete("all")
            self._tl_sig = sig
            self._tl_head = None
            self._tl_hits_counts = []
            self.tl.create_line(0, height - 1.5, width, height - 1.5, fill="#555555")
            self.tl.create_rectangle(0, 0, width - 1, height - 1, outline="#333333")

        # «шипы»: дорисовываем только новые/изменившиеся столбцы
        peak = max(hits) if hits else 0
        col_w = width / float(total)
        counts = self._tl_hits_counts
        for i in range(len(hits)):
            count = hits[i]
            drawn = counts[i] if i < len(counts) else 0
            if count == drawn:
                continue
            if i >= len(counts):
                counts.extend([0] * (i + 1 - len(counts)))
            counts[i] = count
            tag = f"hit{i}"
            self.tl.delete(tag)
            if count <= 0:
                continue
            bar = min(height - 4, 2 + min(count, 8) * 1.15)
            x = i * col_w
            self.tl.create_rectangle(x, height - 2 - bar, max(x + col_w, x + 0.8),
                                     height - 2, fill=GREEN, outline="", tags=tag)
        if len(hits) < len(counts):
            for i in range(len(hits), len(counts)):
                self.tl.delete(f"hit{i}")
            del counts[len(hits):]

        playhead = self._scrub_frame if self._scrubbing else c.current_frame_index
        if playhead is None or playhead < 0:
            return
        x = self._playhead_x(playhead, width, total)
        if self._tl_head is None:
            self._tl_head = self.tl.create_line(x, 1, x, height - 1, fill="#FFC107", width=2)
        else:
            self.tl.coords(self._tl_head, x, 1, x, height - 1)

    def _frame_from_x(self, x: int) -> int:
        return timeline_frame_from_x(x, max(1, self.tl.winfo_width()), self._timeline_total())

    def _timeline_press(self, event) -> None:
        """Клик по полосе: рядом с курсором — тянуть, слева/справа — шаг на кадр."""
        if not (self.c.has_timeline or getattr(self.c.selected_source, "is_video", False)):
            return
        width = max(1, self.tl.winfo_width())
        total = self._timeline_total()
        self.tl.focus_set()
        head_x = self._playhead_x(self.c.current_frame_index, width, total)
        near = abs(event.x - head_x) <= 8
        if not near and not (event.state & 0x0001):  # без Shift — покадровый шаг
            step = 1 if event.x > head_x else -1
            frame = max(0, min(total - 1, self.c.current_frame_index + step))
            if frame != self.c.current_frame_index:
                if self.c.frame_pump.is_playing:
                    self.c.pause()
                self.c.seek_to_frame(frame, resume=False)
            self._scrub_frame = frame
            self._refresh_timeline()
            return
        self._scrubbing = True
        self._scrub_resume = self.c.frame_pump.is_playing
        if self._scrub_resume:
            self.c.pause()          # не даём помпе уехать вперёд во время перетаскивания
        self._scrub_frame = self._frame_from_x(event.x)
        self._refresh_timeline()

    def _timeline_drag(self, event) -> None:
        if not self._scrubbing:
            return
        self._scrub_frame = self._frame_from_x(event.x)
        self._refresh_timeline()

    def _timeline_release(self, event) -> None:
        if not self._scrubbing:
            return
        self._scrubbing = False
        frame = self._frame_from_x(event.x)
        resume = self._scrub_resume
        self._scrub_resume = False
        # Перемотка: показать выбранный кадр (и продолжить прогон, если он шёл).
        self.c.seek_to_frame(frame, resume)
        self._scrub_frame = frame
        self._refresh_timeline()

    def _timeline_step(self, delta: int) -> None:
        """Покадровый шаг стрелками (когда фокус на полосе кадров)."""
        total = self._timeline_total()
        frame = max(0, min(total - 1, self.c.current_frame_index + delta))
        if frame != self.c.current_frame_index:
            if self.c.frame_pump.is_playing:
                self.c.pause()
            self.c.seek_to_frame(frame, resume=False)
            self._scrub_frame = frame
            self._refresh_timeline()

    # ===================================================================== команды
    def _on_conf(self, value: float) -> None:
        self.c.set_confidence(value)

    def _on_nms(self, value: float) -> None:
        self.c.set_nms(value)

    def _pick_model(self) -> None:
        path = filedialog.askopenfilename(
            title="Выбрать .onnx модель", filetypes=[("ONNX", "*.onnx"), ("All", "*.*")])
        if path:
            self.c.load_model(path)

    def _export_csv(self) -> None:
        path = filedialog.asksaveasfilename(defaultextension=".csv",
                                            filetypes=[("CSV", "*.csv")])
        if path:
            self.c.export_csv(path)

    def _export_json(self) -> None:
        path = filedialog.asksaveasfilename(defaultextension=".json",
                                            filetypes=[("JSON", "*.json")])
        if path:
            self.c.export_json(path)

    def _export_frames(self) -> None:
        folder = filedialog.askdirectory(title="Куда сохранить кадры")
        if folder:
            self.c.export_frames(folder)

    def _export_video(self) -> None:
        path = filedialog.asksaveasfilename(
            defaultextension=".mp4",
            filetypes=[("MP4", "*.mp4"), ("AVI (Motion JPEG)", "*.avi")])
        if path:
            self.c.export_video(path)

    def _on_close(self) -> None:
        try:
            self.c.shutdown()
        finally:
            self.root.destroy()


def run_gui(assets_dir: Optional[str] = None) -> int:
    log = LogService()
    controller = ApplicationController(assets_dir=assets_dir, log_service=log)
    root = tk.Tk()
    try:
        style = ttk.Style()
        style.theme_use("default")
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab", background="#111111", foreground=FG,
                        font=FONT_SMALL)
    except Exception:  # noqa: BLE001
        pass
    GridHoundGUI(root, controller)
    root.mainloop()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(run_gui())
