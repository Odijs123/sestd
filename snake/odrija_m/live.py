"""Animated, incremental Q-learning trainer."""

from __future__ import annotations

import json
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from qlearn import QLearner
from train import HERE, MAX_STEPS, TRAIN_SEED_START, create_env

TARGET_GAMES = 1200
TABLE_PATH = HERE / "q_table.json"


class LiveTrainer:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Čūska, kas mācās — Q-learning")
        self.root.minsize(1000, 620)
        self.root.protocol("WM_DELETE_WINDOW", self._close)

        self.learner = self._load_learner()
        self.map_names = ["karte_1", "karte_2", "karte_3", "karte_4", "karte_5", "karte"]
        self.map_var = tk.StringVar(value=self.map_names[0])
        self.speed_var = tk.StringVar(value="Ātri")
        self.running = False
        self.after_id = None
        self.episode_index = 0
        self.epsilon = 1.0
        self.best_score = 0
        self.scores = []
        self.view = None
        self.env = None
        self.steps_in_episode = 0

        self._build_ui()
        self._reset_episode()
        self._render_board()
        self._draw_curve()
        self._update_labels()
        self.root.after(300, self._start)

    def _load_learner(self) -> QLearner:
        try:
            data = json.loads(TABLE_PATH.read_text(encoding="utf-8"))
            return QLearner(
                mode=data["mode"],
                alpha=float(data.get("alpha", 0.1)),
                gamma=float(data.get("gamma", 0.9)),
                seed=42,
                table=data["q"],
            )
        except FileNotFoundError:
            return QLearner(mode="enhanced", seed=42)
        except (ValueError, KeyError, TypeError) as error:
            messagebox.showerror(
                "Q tabulas kļūda",
                "Nevar ielādēt q_table.json: {}".format(error),
                parent=self.root,
            )
            return QLearner(mode="enhanced", seed=42)

    def _build_ui(self) -> None:
        controls = ttk.Frame(self.root, padding=8)
        controls.pack(fill="x")
        self.run_button = ttk.Button(controls, text="Pauze", command=self._toggle)
        self.run_button.pack(side="left", padx=(0, 8))
        ttk.Label(controls, text="Karte:").pack(side="left")
        map_picker = ttk.Combobox(
            controls,
            textvariable=self.map_var,
            values=self.map_names,
            state="readonly",
            width=12,
        )
        map_picker.pack(side="left", padx=(4, 12))
        map_picker.bind("<<ComboboxSelected>>", self._map_changed)
        ttk.Label(controls, text="Ātrums:").pack(side="left")
        speed_picker = ttk.Combobox(
            controls,
            textvariable=self.speed_var,
            values=("Lēni", "Ātri"),
            state="readonly",
            width=9,
        )
        speed_picker.pack(side="left", padx=(4, 12))
        self.games_var = tk.StringVar()
        self.epsilon_var = tk.StringVar()
        self.best_var = tk.StringVar()
        ttk.Label(controls, textvariable=self.games_var).pack(side="left", padx=8)
        ttk.Label(controls, textvariable=self.epsilon_var).pack(side="left", padx=8)
        ttk.Label(controls, textvariable=self.best_var).pack(side="left", padx=8)

        content = ttk.Frame(self.root, padding=(8, 0, 8, 8))
        content.pack(fill="both", expand=True)
        self.board = tk.Canvas(
            content,
            width=480,
            height=480,
            background="#f8fafc",
            highlightthickness=1,
            highlightbackground="#94a3b8",
        )
        self.board.pack(side="left", anchor="nw", padx=(0, 12))
        chart_panel = ttk.Frame(content)
        chart_panel.pack(side="left", fill="both", expand=True)
        ttk.Label(
            chart_panel,
            text="Mācīšanās līkne — āboli katrā spēlē un 50 spēļu vidējais",
        ).pack(anchor="w", pady=(4, 5))
        self.chart = tk.Canvas(
            chart_panel,
            width=480,
            height=300,
            background="white",
            highlightthickness=1,
            highlightbackground="#cbd5e1",
        )
        self.chart.pack(fill="both", expand=True)
        self.status_var = tk.StringVar()
        ttk.Label(self.root, textvariable=self.status_var, padding=8).pack(fill="x")

    def _reset_episode(self) -> None:
        self.env = create_env(self.map_var.get(), TRAIN_SEED_START + self.episode_index)
        self.view = self.env.view()
        self.steps_in_episode = 0

    def _map_changed(self, _event=None) -> None:
        self._reset_episode()
        self._render_board()
        self._update_labels()

    def _toggle(self) -> None:
        if self.running:
            self._pause()
        else:
            self._start()

    def _start(self) -> None:
        if self.episode_index >= TARGET_GAMES:
            self._finish_training()
            return
        self.running = True
        self.run_button.configure(text="Pauze")
        self._schedule()

    def _pause(self) -> None:
        self.running = False
        self.run_button.configure(text="Turpināt")
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None

    def _schedule(self) -> None:
        if self.running:
            delay = 1 if self.speed_var.get() == "Ātri" else 120
            self.after_id = self.root.after(delay, self._tick)

    def _tick(self) -> None:
        self.after_id = None
        if not self.running:
            return
        batch = 10 if self.speed_var.get() == "Ātri" else 1
        for _ in range(batch):
            if not self.running or self.episode_index >= TARGET_GAMES:
                break
            self._take_step()
        self._render_board()
        self._draw_curve()
        self._update_labels()
        if self.episode_index >= TARGET_GAMES:
            self._finish_training()
        else:
            self._schedule()

    def _finish_training(self) -> None:
        self._pause()
        self.run_button.configure(text="Pabeigts", state="disabled")
        try:
            self._save_table()
        except OSError as error:
            self.status_var.set("Neizdevās saglabāt q_table.json: {}".format(error))
            messagebox.showerror("Saglabāšanas kļūda", str(error), parent=self.root)
            return
        self.status_var.set("Treniņš pabeigts; q_table.json ir saglabāts.")

    def _take_step(self) -> None:
        if self.env is None or self.view is None:
            self._reset_episode()
        action = self.learner.choose(self.view, self.epsilon)
        next_view, reward, done = self.env.step(action)
        self.learner.update(self.view, action, reward, next_view, done)
        self.view = next_view
        self.steps_in_episode += 1

        if done or self.steps_in_episode >= MAX_STEPS:
            score = self.env.score
            self.scores.append(score)
            self.best_score = max(self.best_score, score)
            self.episode_index += 1
            self.epsilon = max(0.02, self.epsilon * 0.995)
            if self.episode_index < TARGET_GAMES:
                self._reset_episode()

    def _render_board(self) -> None:
        if self.env is None or self.view is None:
            return
        self.board.delete("all")
        size = min(28, 480 // max(self.env.width, self.env.height))
        offset_x = (480 - self.env.width * size) // 2
        offset_y = (480 - self.env.height * size) // 2
        for row in range(self.env.height):
            for col in range(self.env.width):
                x1, y1 = offset_x + col * size, offset_y + row * size
                color = "#f8fafc"
                if (row, col) in self.env.walls:
                    color = "#334155"
                self.board.create_rectangle(
                    x1, y1, x1 + size, y1 + size,
                    fill=color, outline="#dbe3eb", width=1,
                )
        if self.env.food is not None:
            row, col = self.env.food
            x1, y1 = offset_x + col * size, offset_y + row * size
            self.board.create_oval(
                x1 + 3, y1 + 3, x1 + size - 3, y1 + size - 3,
                fill="#ef4444", outline="",
            )
        for index, (row, col) in enumerate(self.env.snake):
            x1, y1 = offset_x + col * size, offset_y + row * size
            self.board.create_rectangle(
                x1 + 1, y1 + 1, x1 + size - 1, y1 + size - 1,
                fill="#14532d" if index == 0 else "#22c55e",
                outline="",
            )

    def _draw_curve(self) -> None:
        self.chart.delete("all")
        width = max(200, self.chart.winfo_width())
        height = max(180, self.chart.winfo_height())
        left, top, right, bottom = 45, 20, 15, 35
        plot_width, plot_height = width - left - right, height - top - bottom
        recent = self.scores[-250:]
        maximum = max(5, max(recent, default=0))
        self.chart.create_line(
            left, top, left, height - bottom, width - right, height - bottom,
            fill="#64748b",
        )
        for tick in range(0, maximum + 1, max(1, maximum // 4)):
            y = top + plot_height * (1 - tick / maximum)
            self.chart.create_line(left, y, width - right, y, fill="#e5e7eb")
            self.chart.create_text(25, y, text=str(tick), fill="#64748b")
        if recent:
            means = []
            for index, score in enumerate(recent):
                start = max(0, index - 49)
                means.append(sum(recent[start:index + 1]) / (index - start + 1))
            for index, score in enumerate(recent):
                x = left + plot_width * index / max(1, len(recent) - 1)
                y_raw = top + plot_height * (1 - score / maximum)
                y_mean = top + plot_height * (1 - means[index] / maximum)
                if index:
                    previous_x = left + plot_width * (index - 1) / max(1, len(recent) - 1)
                    previous_y = top + plot_height * (1 - means[index - 1] / maximum)
                    self.chart.create_line(
                        previous_x, previous_y, x, y_mean,
                        fill="#2563eb", width=2,
                    )
                self.chart.create_oval(
                    x - 1.5, y_raw - 1.5, x + 1.5, y_raw + 1.5,
                    fill="#94a3b8", outline="",
                )
        self.chart.create_text(
            width - 190, 12, text="punkti: spēles · līnija: vidējais",
            fill="#2563eb", anchor="w",
        )

    def _update_labels(self) -> None:
        self.games_var.set(
            "Spēle: {}/{}".format(min(self.episode_index + 1, TARGET_GAMES), TARGET_GAMES)
        )
        self.epsilon_var.set("ε: {:.3f}".format(self.epsilon))
        self.best_var.set("Labākais: {}".format(self.best_score))
        average = sum(self.scores[-50:]) / max(1, len(self.scores[-50:]))
        self.status_var.set(
            "Karte: {} | Gājieni šajā spēlē: {} | Āboli šajā spēlē: {} | "
            "50 spēļu vidējais: {:.2f}".format(
                self.map_var.get(),
                self.steps_in_episode,
                self.env.score if self.env is not None else 0,
                average,
            )
        )

    def _save_table(self) -> None:
        data = {
            "mode": self.learner.mode,
            "q": self.learner.q,
            "experiment": "live",
            "alpha": self.learner.alpha,
            "gamma": self.learner.gamma,
            "games": self.episode_index,
        }
        TABLE_PATH.write_text(
            json.dumps(data, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )

    def _close(self) -> None:
        self._pause()
        try:
            self._save_table()
        except OSError as error:
            messagebox.showerror("Saglabāšanas kļūda", str(error), parent=self.root)
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    LiveTrainer(root)
    root.mainloop()


if __name__ == "__main__":
    main()
