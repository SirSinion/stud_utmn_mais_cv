import random
import tkinter as tk
from tkinter import ttk

from src.plotting import make_plot
from src.ui import BAD_COLOR, OK_COLOR, side_panel

from .common import COLORS
from .transforms import eye, matmul, rotate

class QuizTab(ttk.Frame):
    def __init__(self, master):
        super().__init__(master)
        self.ax, self.canvas = make_plot(self, "3d")
        self.correct = self.total = 0

        panel = side_panel(self, padding=0)
        ttk.Label(panel, text="Какая система показана?").pack(pady=8)

        self.buttons = [ttk.Button(panel, text=t, command=lambda r=r: self.answer(r))
                        for t, r in (("Правая", True), ("Левая", False))]
        for b in self.buttons:
            b.pack(fill=tk.X, pady=2)
        self.result = tk.Label(panel, )
        self.result.pack(pady=10)
        ttk.Button(panel, text="Следующая", command=self.new_round).pack(fill=tk.X)
        self.score = ttk.Label(panel)
        self.score.pack(pady=10)
        self.new_round()

    def new_round(self):
        self.is_right = random.choice((True, False))
        r = eye(3)
        for i, j in ((1, 2), (2, 0), (0, 1)):
            r = matmul(rotate(random.uniform(0, 360), 3, i, j), r)
        z = 1 if self.is_right else -1
        basis = {"X": (1, 0, 0), "Y": (0, 1, 0), "Z": (0, 0, z)}

        ax = self.ax
        ax.cla()
        ax.set_proj_type("persp")
        ax.set_axis_off()
        ax.set_box_aspect((1, 1, 1), zoom=1.6)
        ax.set(xlim=(-1, 1), ylim=(-1, 1), zlim=(-1, 1))
        for name, v in basis.items():
            v = [sum(r[i][k] * v[k] for k in range(3)) for i in range(3)]
            ax.quiver(0, 0, 0, *v, color=COLORS[name], linewidth=3, arrow_length_ratio=0.15)
            ax.text(*(1.15 * c for c in v), name, color=COLORS[name], fontsize=16, fontweight="bold")
        self.canvas.draw_idle()

        self.result.config(text="")
        for b in self.buttons:
            b.state(["!disabled"])
        self.score.config(text=f"Счёт: {self.correct} из {self.total}")

    def answer(self, says_right):
        ok = says_right == self.is_right
        self.total += 1
        self.correct += ok
        truth = "правая" if self.is_right else "левая"

        self.result.config(text=("Верно!" if ok else "Неверно!") + f": это {truth} система",
                           fg=OK_COLOR if ok else BAD_COLOR)
        for b in self.buttons:
            b.state(["disabled"])
        self.score.config(text=f"Счёт: {self.correct} из {self.total}")
