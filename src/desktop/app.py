import json
import queue
import threading
import tkinter as tk
from tkinter import ttk
from typing import Any, Callable

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from src.desktop.client import ApiClient, ApiError

STATES = [
    "LA",
    "PA",
    "FL",
    "TN",
    "IN",
    "MO",
    "AZ",
    "NJ",
    "NV",
    "AB",
    "CA",
    "ID",
    "DE",
    "IL",
]


def _try_number(raw: str, cast: Callable[[str], Any]) -> Any:
    """Пробует привести строку к числу; если введены буквы, отдаёт строку как есть,
    чтобы валидацию выполнил сервер (Pydantic -> 422)."""
    text = raw.strip()
    try:
        return cast(text)
    except ValueError:
        return text


class App(tk.Tk):
    def __init__(self, client: ApiClient):
        super().__init__()
        self.client = client
        self.results: queue.Queue[tuple[str, str, Any]] = queue.Queue()
        self.buttons: list[ttk.Button] = []

        self.title("Yelp — Прогноз популярности заведений и визуальная аналитика")
        self.geometry("1120x660")
        self.minsize(960, 580)

        self._build_ui()
        self.after(100, self.poll)

    def _build_ui(self) -> None:
        pad = {"padx": 6, "pady": 4}

        # Двухколоночная компоновка: слева форма и JSON-ответ, справа график
        main_frame = ttk.Frame(self)
        main_frame.pack(fill="both", expand=True, padx=10, pady=6)
        main_frame.columnconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(0, weight=1)

        left_col = ttk.Frame(main_frame)
        left_col.grid(row=0, column=0, sticky="nsew", padx=(0, 6))

        right_col = ttk.LabelFrame(main_frame, text="Визуальная аналитика (график)")
        right_col.grid(row=0, column=1, sticky="nsew", padx=(6, 0))

        # --- Блок 1: Сервис и статистика ---
        top_frame = ttk.LabelFrame(
            left_col, text="Состояние сервиса, группы и важность признаков"
        )
        top_frame.pack(fill="x", pady=(0, 6))

        ttk.Label(top_frame, text="Штат (группа):").grid(
            row=0, column=0, sticky="w", **pad
        )
        self.group_var = tk.StringVar(value="LA")
        ttk.Entry(top_frame, textvariable=self.group_var, width=8).grid(
            row=0, column=1, sticky="w", **pad
        )

        ttk.Label(top_frame, text="Топ признаков:").grid(
            row=0, column=2, sticky="w", **pad
        )
        self.limit_var = tk.StringVar(value="5")
        ttk.Entry(top_frame, textvariable=self.limit_var, width=6).grid(
            row=0, column=3, sticky="w", **pad
        )

        btn_health = ttk.Button(
            top_frame, text="1. Проверить сервер", command=self.on_health
        )
        btn_health.grid(row=1, column=0, columnspan=2, sticky="ew", **pad)

        btn_stats = ttk.Button(
            top_frame, text="2. Статистика группы", command=self.on_group_stats
        )
        btn_stats.grid(row=1, column=2, sticky="ew", **pad)

        btn_top = ttk.Button(
            top_frame, text="3. Топ признаков", command=self.on_top_features
        )
        btn_top.grid(row=1, column=3, sticky="ew", **pad)

        self.buttons.extend([btn_health, btn_stats, btn_top])

        # --- Блок 2: Поля для POST /predict и /predict/timeline ---
        pred_frame = ttk.LabelFrame(left_col, text="Параметры заведения и прогноз")
        pred_frame.pack(fill="x", pady=(0, 6))

        self.state_var = tk.StringVar(value="LA")
        self.bstars_var = tk.StringVar(value="4.5")
        self.stars_var = tk.StringVar(value="5")
        self.useful_var = tk.StringVar(value="3")
        self.open_var = tk.StringVar(value="1")
        self.date_var = tk.StringVar(value="2018-06-15")

        ttk.Label(pred_frame, text="Штат (state):").grid(
            row=0, column=0, sticky="w", **pad
        )
        ttk.Combobox(
            pred_frame, textvariable=self.state_var, values=STATES, width=10
        ).grid(row=0, column=1, sticky="w", **pad)

        ttk.Label(pred_frame, text="Рейтинг (1.0–5.0):").grid(
            row=0, column=2, sticky="w", **pad
        )
        ttk.Entry(pred_frame, textvariable=self.bstars_var, width=10).grid(
            row=0, column=3, sticky="w", **pad
        )

        ttk.Label(pred_frame, text="Оценка (1–5):").grid(
            row=1, column=0, sticky="w", **pad
        )
        ttk.Entry(pred_frame, textvariable=self.stars_var, width=12).grid(
            row=1, column=1, sticky="w", **pad
        )

        ttk.Label(pred_frame, text="useful (0–500):").grid(
            row=1, column=2, sticky="w", **pad
        )
        ttk.Entry(pred_frame, textvariable=self.useful_var, width=10).grid(
            row=1, column=3, sticky="w", **pad
        )

        ttk.Label(pred_frame, text="Открыто (0/1):").grid(
            row=2, column=0, sticky="w", **pad
        )
        ttk.Entry(pred_frame, textvariable=self.open_var, width=12).grid(
            row=2, column=1, sticky="w", **pad
        )

        ttk.Label(pred_frame, text="Дата (YYYY-MM-DD):").grid(
            row=2, column=2, sticky="w", **pad
        )
        ttk.Entry(pred_frame, textvariable=self.date_var, width=12).grid(
            row=2, column=3, sticky="w", **pad
        )

        ttk.Label(pred_frame, text="Текст отзыва (от 15 символов):").grid(
            row=3, column=0, columnspan=4, sticky="w", padx=6, pady=(6, 0)
        )
        self.text_box = tk.Text(pred_frame, height=3, wrap="word")
        self.text_box.insert(
            "1.0", "Amazing food and great service, highly recommend this restaurant!"
        )
        self.text_box.grid(row=4, column=0, columnspan=4, sticky="ew", padx=6, pady=4)

        btn_predict = ttk.Button(
            pred_frame, text="4. Получить предсказание", command=self.on_predict
        )
        btn_predict.grid(row=5, column=0, columnspan=2, sticky="ew", padx=6, pady=6)

        btn_timeline = ttk.Button(
            pred_frame,
            text="5. Прогноз по времени (график)",
            command=self.on_predict_timeline,
        )
        btn_timeline.grid(row=5, column=2, columnspan=2, sticky="ew", padx=6, pady=6)

        self.buttons.extend([btn_predict, btn_timeline])
        pred_frame.columnconfigure(1, weight=1)
        pred_frame.columnconfigure(3, weight=1)

        # --- Блок 3: Область текстового ответа ---
        out_frame = ttk.LabelFrame(left_col, text="Ответ сервиса (JSON)")
        out_frame.pack(fill="both", expand=True)

        self.output = tk.Text(out_frame, height=10, wrap="word", state="disabled")
        self.output.pack(fill="both", expand=True, padx=6, pady=6)

        # --- Блок 4: Встроенный график matplotlib ---
        self.fig = Figure(figsize=(5.5, 4.8), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self._draw_empty_chart()

        self.canvas = FigureCanvasTkAgg(self.fig, master=right_col)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=6, pady=6)

        # --- Строка состояния ---
        self.status_var = tk.StringVar(value=f"Готово | API: {self.client.base_url}")
        status_bar = ttk.Label(
            self, textvariable=self.status_var, relief="sunken", anchor="w"
        )
        status_bar.pack(fill="x", padx=10, pady=(0, 8))

    def _draw_empty_chart(self) -> None:
        self.ax.clear()
        self.ax.text(
            0.5,
            0.5,
            "Нажмите «5. Прогноз по времени (график)»\nили «3. Топ признаков» для визуализации",
            ha="center",
            va="center",
            fontsize=10,
            color="gray",
            transform=self.ax.transAxes,
        )
        self.ax.set_xticks([])
        self.ax.set_yticks([])

    def _draw_timeline_chart(self, data: dict[str, Any]) -> None:
        points = data.get("points", [])
        if not points:
            self._draw_empty_chart()
            self.canvas.draw()
            return

        labels = [p["period"][5:] for p in points]  # '01'..'12'
        values = [p["prediction"] for p in points]
        year = data.get("year", "")

        self.ax.clear()
        self.ax.plot(labels, values, marker="o", linewidth=2, color="teal")
        self.ax.fill_between(
            range(len(labels)), values, min(values) * 0.95, alpha=0.12, color="teal"
        )
        for idx, val in enumerate(values):
            self.ax.annotate(
                f"{val:.0f}",
                (idx, val),
                textcoords="offset points",
                xytext=(0, 6),
                ha="center",
                fontsize=8,
            )
        self.ax.set_title(f"Прогноз популярности (review_count) по месяцам {year} г.")
        self.ax.set_xlabel("Месяц")
        self.ax.set_ylabel("Прогноз числа отзывов (шт.)")
        self.ax.grid(True, linestyle="--", alpha=0.5)
        self.fig.tight_layout()
        self.canvas.draw()

    def _draw_features_chart(self, items: list[dict[str, Any]]) -> None:
        if not items:
            self._draw_empty_chart()
            self.canvas.draw()
            return

        names = [it["feature"] for it in items][::-1]
        vals = [it["importance"] for it in items][::-1]

        self.ax.clear()
        self.ax.barh(names, vals, color="steelblue", edgecolor="black")
        self.ax.set_title("Важность признаков модели (Permutation Importance)")
        self.ax.set_xlabel("Рост MAE при перемешивании")
        self.ax.grid(axis="x", linestyle="--", alpha=0.5)
        self.fig.tight_layout()
        self.canvas.draw()

    def _collect_payload(self) -> dict[str, Any]:
        return {
            "state": self.state_var.get().strip(),
            "business_stars": _try_number(self.bstars_var.get(), float),
            "stars": _try_number(self.stars_var.get(), int),
            "useful": _try_number(self.useful_var.get(), int),
            "is_open": _try_number(self.open_var.get(), int),
            "date": self.date_var.get().strip(),
            "text": self.text_box.get("1.0", "end").strip(),
        }

    def _set_busy(self, busy: bool, message: str) -> None:
        state = "disabled" if busy else "normal"
        for btn in self.buttons:
            btn.config(state=state)
        self.status_var.set(message)

    def _write_output(self, text: str) -> None:
        self.output.config(state="normal")
        self.output.delete("1.0", "end")
        self.output.insert("1.0", text)
        self.output.config(state="disabled")

    def _start_request(self, label: str, func: Callable[[], Any]) -> None:
        self._set_busy(True, f"Запрос отправлен ({label})...")
        threading.Thread(target=self._worker, args=(label, func), daemon=True).start()

    def _worker(self, label: str, func: Callable[[], Any]) -> None:
        try:
            data = func()
            self.results.put(("ok", label, data))
        except ApiError as err:
            self.results.put(("error", label, str(err)))
        except Exception as err:
            self.results.put(("error", label, f"Непредвиденная ошибка: {err}"))

    def poll(self) -> None:
        while not self.results.empty():
            kind, label, payload = self.results.get()
            if kind == "ok":
                formatted = json.dumps(payload, ensure_ascii=False, indent=2)
                self._write_output(formatted)
                if label == "POST /predict/timeline":
                    self._draw_timeline_chart(payload)
                elif label == "GET /features/top":
                    self._draw_features_chart(payload)
                self._set_busy(False, f"Успешно ({label})")
            else:
                self._write_output(str(payload))
                self._set_busy(False, f"Ошибка ({label}): {payload}")
        self.after(100, self.poll)

    def on_health(self) -> None:
        self._start_request("GET /health", self.client.health)

    def on_group_stats(self) -> None:
        group = self.group_var.get()
        self._start_request(
            f"GET /groups/{group}/stats", lambda: self.client.group_stats(group)
        )

    def on_top_features(self) -> None:
        limit = _try_number(self.limit_var.get(), int)
        self._start_request(
            "GET /features/top", lambda: self.client.top_features(limit=limit)
        )

    def on_predict(self) -> None:
        payload = self._collect_payload()
        self._start_request("POST /predict", lambda: self.client.predict(payload))

    def on_predict_timeline(self) -> None:
        payload = self._collect_payload()
        self._start_request(
            "POST /predict/timeline", lambda: self.client.predict_timeline(payload)
        )


def main() -> None:
    client = ApiClient()
    app = App(client)
    app.mainloop()


if __name__ == "__main__":
    main()
