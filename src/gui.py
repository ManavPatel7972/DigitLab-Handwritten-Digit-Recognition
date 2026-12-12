import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageDraw, ImageTk
import numpy as np


class DigitRecognitionApp:
    BG = "#101522"
    PANEL = "#182235"
    PANEL_LIGHT = "#202d43"
    TEXT = "#f3f6fc"
    MUTED = "#9aa9bd"
    ACCENT = "#6c8cff"
    GREEN = "#35c995"
    CANVAS_BG = "#080d17"

    def __init__(self, root, predictor):
        self.root = root
        self.predictor = predictor
        self.root.title("DigitLab | Handwritten Digit Recognition")
        self.root.geometry("1120x650")
        self.root.minsize(940, 600)
        self.root.configure(bg=self.BG)

        self.canvas_width = 560
        self.canvas_height = 430
        self.brush_size = 22
        self.is_drawing = False
        self.last_point = None
        self.after_id = None
        self.history = []
        self._new_pil_canvas()

        self._configure_styles()
        self._build_layout()
        self._bind_events()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _new_pil_canvas(self):
        self.image = Image.new("L", (self.canvas_width, self.canvas_height), 0)
        self.image_draw = ImageDraw.Draw(self.image)

    def _configure_styles(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(
            "Digit.Horizontal.TScale",
            background=self.PANEL,
            troughcolor=self.PANEL_LIGHT,
        )

    def _build_layout(self):
        outer = tk.Frame(self.root, bg=self.BG)
        outer.pack(fill="both", expand=True, padx=34, pady=26)

        header = tk.Frame(outer, bg=self.BG)
        header.pack(fill="x", pady=(0, 22))
        tk.Label(
            header,
            text="DigitLab",
            bg=self.BG,
            fg=self.TEXT,
            font=("Segoe UI", 27, "bold"),
        ).pack(anchor="w")
        instruction = tk.Frame(header, bg=self.BG)
        instruction.pack(anchor="w", pady=(4, 0))
        tk.Label(
            instruction,
            text="DRAW A DIGIT (0–9)  •  PRESS",
            bg=self.BG,
            fg=self.MUTED,
            font=("Segoe UI", 9, "bold"),
        ).pack(side="left")
        tk.Label(
            instruction,
            text=" C ",
            bg=self.BG,
            fg="#ff6b6b",
            font=("Segoe UI", 9, "bold"),
        ).pack(side="left")
        tk.Label(
            instruction,
            text="TO CLEAR  •  PRESS",
            bg=self.BG,
            fg=self.MUTED,
            font=("Segoe UI", 9, "bold"),
        ).pack(side="left")
        tk.Label(
            instruction,
            text=" Q ",
            bg=self.BG,
            fg="#ff6b6b",
            font=("Segoe UI", 9, "bold"),
        ).pack(side="left")
        tk.Label(
            instruction,
            text="TO QUIT",
            bg=self.BG,
            fg=self.MUTED,
            font=("Segoe UI", 9, "bold"),
        ).pack(side="left")

        body = tk.Frame(outer, bg=self.BG)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=2)
        body.rowconfigure(0, weight=1)

        # Drawing panel
        draw_panel = tk.Frame(
            body, bg=self.PANEL, highlightthickness=1, highlightbackground="#293750"
        )
        draw_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 16))
        draw_header = tk.Frame(draw_panel, bg=self.PANEL)
        draw_header.pack(fill="x", padx=22, pady=(19, 12))
        tk.Label(
            draw_header,
            text="Drawing canvas",
            bg=self.PANEL,
            fg=self.TEXT,
            font=("Segoe UI", 15, "bold"),
        ).pack(side="left")
        tk.Label(
            draw_header,
            text="MOUSE / TOUCHPAD",
            bg=self.PANEL,
            fg=self.MUTED,
            font=("Segoe UI", 8, "bold"),
        ).pack(side="right")

        controls = tk.Frame(draw_panel, bg=self.PANEL, height=52)
        controls.pack_propagate(False)
        controls.pack(side="bottom", fill="x", padx=22, pady=(0, 14))
        self.predict_button = self._button(
            controls, "Predict digit  →", self.predict_now, self.ACCENT, self.TEXT
        )
        self.predict_button.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self._button(controls, "Undo", self.undo, self.PANEL_LIGHT, self.TEXT).pack(
            side="left", padx=4
        )
        self._button(controls, "Clear", self.clear_canvas, "#3a2633", "#ffb7c5").pack(
            side="left", padx=(4, 0)
        )

        canvas_wrap = tk.Frame(
            draw_panel,
            bg=self.CANVAS_BG,
            highlightthickness=1,
            highlightbackground="#34425a",
        )
        canvas_wrap.pack(fill="both", expand=True, padx=22, pady=(0, 12))
        self.canvas = tk.Canvas(
            canvas_wrap,
            width=self.canvas_width,
            height=self.canvas_height,
            bg=self.CANVAS_BG,
            cursor="pencil",
            highlightthickness=0,
        )
        self.canvas.pack(fill="both", expand=True)

        # Result panel
        result_panel = tk.Frame(
            body, bg=self.PANEL, highlightthickness=1, highlightbackground="#293750"
        )
        result_panel.grid(row=0, column=1, sticky="nsew")
        tk.Label(
            result_panel,
            text="MODEL PREDICTION",
            bg=self.PANEL,
            fg=self.MUTED,
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", padx=24, pady=(23, 12))

        prediction_card = tk.Frame(result_panel, bg=self.PANEL_LIGHT)
        prediction_card.pack(fill="x", padx=22)
        tk.Label(
            prediction_card,
            text="PREDICTED DIGIT",
            bg=self.PANEL_LIGHT,
            fg=self.MUTED,
            font=("Segoe UI", 8, "bold"),
        ).pack(pady=(17, 0))
        self.digit_label = tk.Label(
            prediction_card,
            text="—",
            bg=self.PANEL_LIGHT,
            fg=self.TEXT,
            font=("Segoe UI", 76, "bold"),
        )
        self.digit_label.pack(pady=(0, 3))
        self.confidence_label = tk.Label(
            prediction_card,
            text="Draw something to begin",
            bg=self.PANEL_LIGHT,
            fg=self.MUTED,
            font=("Segoe UI", 10),
        )
        self.confidence_label.pack(pady=(0, 18))

        tk.Label(
            result_panel,
            text="CONFIDENCE",
            bg=self.PANEL,
            fg=self.MUTED,
            font=("Segoe UI", 8, "bold"),
        ).pack(anchor="w", padx=24, pady=(25, 8))
        self.confidence_value = tk.Label(
            result_panel,
            text="—",
            bg=self.PANEL,
            fg=self.GREEN,
            font=("Segoe UI", 20, "bold"),
        )
        self.confidence_value.pack(anchor="w", padx=24)
        self.progress_bg = tk.Frame(result_panel, bg="#2c3a50", height=8)
        self.progress_bg.pack(fill="x", padx=24, pady=(9, 22))
        self.progress_fill = tk.Frame(
            self.progress_bg, bg=self.GREEN, height=8, width=0
        )
        self.progress_fill.place(x=0, y=0, relheight=1)

        tk.Label(
            result_panel,
            text="TOP PREDICTIONS",
            bg=self.PANEL,
            fg=self.MUTED,
            font=("Segoe UI", 8, "bold"),
        ).pack(anchor="w", padx=24, pady=(0, 10))
        self.top_frame = tk.Frame(result_panel, bg=self.PANEL)
        self.top_frame.pack(fill="x", padx=24)
        self.top_labels = []
        for _ in range(3):
            row = tk.Frame(self.top_frame, bg=self.PANEL)
            row.pack(fill="x", pady=5)
            name = tk.Label(
                row,
                text="—",
                bg=self.PANEL,
                fg=self.TEXT,
                font=("Segoe UI", 10, "bold"),
                width=5,
                anchor="w",
            )
            name.pack(side="left")
            bar_bg = tk.Frame(row, bg="#2c3a50", height=7)
            bar_bg.pack(side="left", fill="x", expand=True, padx=8)
            bar = tk.Frame(bar_bg, bg=self.ACCENT, height=7, width=0)
            bar.place(x=0, y=0, relheight=1)
            pct = tk.Label(
                row,
                text="",
                bg=self.PANEL,
                fg=self.MUTED,
                font=("Segoe UI", 9),
                width=8,
                anchor="e",
            )
            pct.pack(side="right")
            self.top_labels.append((name, bar_bg, bar, pct))

        self.status = tk.Label(
            outer,
            text="READY  •  Your trained Keras model is loaded",
            bg=self.BG,
            fg=self.MUTED,
            font=("Segoe UI", 9),
        )
        self.status.pack(anchor="w", pady=(14, 0))

    def _button(self, parent, text, command, bg, fg):
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=bg,
            fg=fg,
            activebackground=bg,
            activeforeground=fg,
            relief="flat",
            bd=0,
            cursor="hand2",
            font=("Segoe UI", 10, "bold"),
            padx=18,
            pady=12,
        )

    def _bind_events(self):
        self.canvas.bind("<ButtonPress-1>", self._start_draw)
        self.canvas.bind("<B1-Motion>", self._draw)
        self.canvas.bind("<ButtonRelease-1>", self._finish_draw)
        self.root.bind_all("<KeyPress>", self._handle_keypress)

    def _handle_keypress(self, event):
        if event.keysym.lower() == "c":
            self.clear_canvas()
            return "break"
        if event.keysym.lower() == "q":
            self._on_close()
            return "break"

    def _canvas_point(self, event):
        x = max(0, min(self.canvas_width - 1, event.x))
        y = max(0, min(self.canvas_height - 1, event.y))
        return x, y

    def _start_draw(self, event):
        self.is_drawing = True
        self.last_point = self._canvas_point(event)
        self._add_history()
        self._draw_dot(*self.last_point)

    def _draw(self, event):
        if not self.is_drawing:
            return
        point = self._canvas_point(event)
        x1, y1 = self.last_point
        x2, y2 = point
        self.canvas.create_line(
            x1,
            y1,
            x2,
            y2,
            fill="#ffffff",
            width=self.brush_size,
            capstyle=tk.ROUND,
            joinstyle=tk.ROUND,
            smooth=True,
        )
        self.image_draw.line((x1, y1, x2, y2), fill=255, width=self.brush_size)
        radius = self.brush_size // 2
        self.image_draw.ellipse(
            (x2 - radius, y2 - radius, x2 + radius, y2 + radius), fill=255
        )
        self.last_point = point
        self._schedule_prediction()

    def _draw_dot(self, x, y):
        radius = self.brush_size // 2
        self.canvas.create_oval(
            x - radius,
            y - radius,
            x + radius,
            y + radius,
            fill="#ffffff",
            outline="#ffffff",
        )
        self.image_draw.ellipse(
            (x - radius, y - radius, x + radius, y + radius), fill=255
        )
        self._schedule_prediction()

    def _finish_draw(self, _event):
        self.is_drawing = False
        self.last_point = None
        self._schedule_prediction(delay=180)

    def _schedule_prediction(self, delay=500):
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
        self.after_id = self.root.after(delay, self.predict_now)

    def _add_history(self):
        self.history.append(self.image.copy())
        if len(self.history) > 30:
            self.history.pop(0)

    def undo(self):
        if not self.history:
            return
        self.image = self.history.pop()
        self.image_draw = ImageDraw.Draw(self.image)
        self._redraw_canvas()
        self._reset_prediction()

    def _redraw_canvas(self):
        self.canvas.delete("all")
        display = ImageTk.PhotoImage(self.image.convert("RGB"))
        self.canvas._image_ref = display
        self.canvas.create_image(0, 0, image=display, anchor="nw")

    def clear_canvas(self):
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None
        self.is_drawing = False
        self.last_point = None
        self._new_pil_canvas()
        self.canvas.delete("all")
        self.history.clear()
        self._reset_prediction()
        self.status.config(text="CANVAS CLEARED  •  Draw a digit from 0 to 9")

    def _reset_prediction(self):
        self.digit_label.config(text="—")
        self.confidence_label.config(text="Draw something to begin")
        self.confidence_value.config(text="—")
        self.progress_fill.place_configure(width=0)
        for name, _bg, bar, pct in self.top_labels:
            name.config(text="—")
            bar.place_configure(width=0)
            pct.config(text="")

    def predict_now(self):
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None
        try:
            drawing = np.asarray(self.image, dtype=np.uint8)
            result = self.predictor.predict(drawing)
            digit = result["digit"]
            confidence = result["confidence"]
            probabilities = result["probabilities"]

            self.digit_label.config(text=str(digit))
            self.confidence_label.config(text="Model prediction complete")
            self.confidence_value.config(text=f"{confidence * 100:.2f}%")
            self.progress_fill.place_configure(
                width=max(1, int(self.progress_bg.winfo_width() * confidence))
            )

            top_indices = np.argsort(probabilities)[::-1][:3]
            for (name, bar_bg, bar, pct), index in zip(self.top_labels, top_indices):
                probability = float(probabilities[index])
                name.config(text=f"Digit {int(index)}")
                pct.config(text=f"{probability * 100:.1f}%")
                bar.place_configure(
                    width=max(1, int(max(bar_bg.winfo_width(), 1) * probability))
                )
            self.status.config(
                text=f"SUCCESS  •  Predicted digit {digit}  •  Automatic recognition enabled",
                fg=self.GREEN,
            )
        except ValueError as exc:
            self._reset_prediction()
            self.status.config(text=str(exc), fg="#ffb7c5")
        except Exception as exc:
            self.status.config(text=f"Prediction error: {exc}", fg="#ffb7c5")

    def _on_close(self):
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
        self.root.destroy()
