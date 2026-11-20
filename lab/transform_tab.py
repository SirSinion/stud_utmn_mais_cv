import tkinter as tk
from tkinter import ttk

import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from src.plotting import make_plot
from src.ui import MONO_FONT, side_panel

from .common import COLORS
from .transforms import apply_ops, rotate, scale, translate

class TransformTab(ttk.Frame):
    HOUSE = [(1, 1), (4, 1), (4, 3.5), (2.5, 5), (1, 3.5)]
    PYRAMID = [(1, 1, 0), (3, 1, 0), (3, 3, 0), (1, 3, 0), (2, 2, 2.5)]
    FACES = [(0, 1, 2, 3), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)]

    def __init__(self, master, dim):
        super().__init__(master)
        self.dim, self.n = dim, dim + 1
        self.base = self.HOUSE if dim == 2 else self.PYRAMID
        self.ops = []
        self.ax, self.canvas = make_plot(self, "3d" if dim == 3 else None)

        panel = side_panel(self, padding=10)
        self.right = tk.BooleanVar(value=True)
        self.numpy = tk.BooleanVar(value=False)
        for var, options in ((self.right, ("правая", "левая")), (self.numpy, ("вручную", "numpy"))):
            row = ttk.Frame(panel)
            row.pack(fill=tk.X)
            for value, text in zip((var.get(), not var.get()), options):
                ttk.Radiobutton(row, text=text, value=value, variable=var, command=self.refresh).pack(side=tk.LEFT)

        axes = "xyz"[:dim]
        rot_names = ("угол°",) if dim == 2 else ("X°", "Y°", "Z°")
        self.fields = {}
        for title, names, default in (("Сдвиг", [f"d{a}" for a in axes], 1),
                                      ("Поворот", rot_names, 30),
                                      ("Масштаб", [f"s{a}" for a in axes], 1.5)):
            row = ttk.Frame(panel)
            row.pack(fill=tk.X, pady=2)
            entries = [tk.StringVar(value=str(default)) for _ in names]
            for name, var in zip(names, entries):
                ttk.Label(row, text=name).pack(side=tk.LEFT)
                ttk.Entry(row, textvariable=var, width=5).pack(side=tk.LEFT, padx=(1, 4))
            ttk.Button(row, text=title, width=9, command=lambda t=title, e=entries: self.add(t, e)).pack(side=tk.RIGHT)
        ttk.Button(panel, text="Сброс", command=lambda: (self.ops.clear(), self.refresh())).pack(fill=tk.X, pady=4)

        self.info = tk.Text(panel, width=40, height=20, font=MONO_FONT, relief=tk.FLAT, bg="#f6f6f6")
        self.info.pack(fill=tk.BOTH, expand=True)
        self.refresh()

    def add(self, title, entries):
        try:
            v = [float(e.get().replace(",", ".")) for e in entries]
        except ValueError:
            return
        if title == "Сдвиг":
            self.ops.append(translate(*v))
        elif title == "Масштаб":
            self.ops.append(scale(*v))
        elif self.dim == 2:
            self.ops.append(rotate(v[0], 3))
        else:
            self.ops += [rotate(a, 4, i, j) for a, (i, j) in zip(v, ((1, 2), (2, 0), (0, 1))) if a]
        self.refresh()

    def refresh(self):
        m, pts = apply_ops(self.ops, self.base, self.numpy.get())
        text = ["Суммарная матрица:"] + [" ".join(f"{v:8.3f}" for v in row) for row in m] + ["", "Вершины:"]
        text += [f"P{i + 1}: " + ", ".join(f"{v:7.2f}" for v in p) for i, p in enumerate(pts)]
        self.info.delete("1.0", tk.END)
        self.info.insert("1.0", "\n".join(text))
        (self.draw2d if self.dim == 2 else self.draw3d)(pts)
        self.canvas.draw_idle()

    def draw2d(self, pts):
        right, ax = self.right.get(), self.ax
        ax.cla()
        ax.set_aspect("equal")
        ax.grid(color="#e5e5e5")
        e = max([6.0] + [abs(c) * 1.15 for p in pts for c in p])
        ax.set(xlim=(-e, e), ylim=(-e, e) if right else (e, -e))
        for name, end in (("X", (e, 0)), ("Y", (0, e))):
            ax.annotate("", end, (-end[0], -end[1]), arrowprops=dict(arrowstyle="-|>", color=COLORS[name], lw=2))
            ax.text(end[0] * 0.95 + e * 0.03, end[1] * 0.95 + e * 0.03, name, color=COLORS[name], fontsize=15)
        r, t = e * 0.2, np.radians(np.arange(5, 86))
        ax.plot(r * np.cos(t), r * np.sin(t), color="purple")
        ax.annotate("", (r * np.cos(t[-1]), r * np.sin(t[-1])), (r * np.cos(t[-3]), r * np.sin(t[-3])),
                    arrowprops=dict(arrowstyle="-|>", color="purple"))
        ax.set_title(f"{'Правая' if right else 'Левая'} система: поворот X→Y — "
                     f"{'против часовой стрелки' if right else 'по часовой стрелке'}")
        ax.fill(*zip(*pts), color="orange", alpha=0.5, edgecolor="#e65100", lw=2)

    def draw3d(self, pts):
        right, ax = self.right.get(), self.ax
        show = (lambda p: p) if right else (lambda p: (p[1], p[0], p[2]))
        view = (ax.elev, ax.azim) if ax.has_data() else (22, -55)
        ax.cla()
        ax.set_axis_off()
        ax.set_box_aspect((1, 1, 1), zoom=1.5)
        ax.view_init(*view)
        e = max([4.0] + [abs(c) * 1.15 for p in pts for c in p])
        ax.set(xlim=(-e, e), ylim=(-e, e), zlim=(-e, e))
        for k, name in enumerate("XYZ"):
            u = np.eye(3)[k]
            ax.quiver(0, 0, 0, *show(u * e), color=COLORS[name], lw=2.5, arrow_length_ratio=0.08)
            ax.text(*show(u * e * 1.08), name, color=COLORS[name], fontsize=15)
            a, b = np.eye(3)[(k + 1) % 3], np.eye(3)[(k + 2) % 3]
            t = np.radians(np.arange(0, 271, 10))[:, None]
            arc = [show(p) for p in u * e * 0.75 + e * 0.12 * (np.cos(t) * a + np.sin(t) * b)]
            ax.plot(*zip(*arc), color=COLORS[name])
            ax.quiver(*arc[-2], *(np.subtract(arc[-1], arc[-2])), color=COLORS[name], arrow_length_ratio=2.5)
        d = [show(p) for p in pts]
        ax.add_collection3d(Poly3DCollection([[d[i] for i in f] for f in self.FACES],
                                             facecolor="orange", alpha=0.4, edgecolor="#e65100"))
        ax.set_title(f"{'Правая' if right else 'Левая'} система: положительный поворот вокруг оси —\n"
                     f"{'против' if right else 'по'} часовой стрелке, если смотреть с конца оси")
