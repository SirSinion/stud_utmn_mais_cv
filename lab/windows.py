import tkinter as tk
from tkinter import ttk

from src.plotting import plot_window

from . import imgmath as im

NAMES = ("Ч/б (интенсивность)", "R", "G", "B")
COLORS = ("gray", "red", "green", "blue")

def rows(values, w):
    return [values[i:i + w] for i in range(0, len(values), w)]

def show_channels(root, pic):
    _, fig, canvas = plot_window(root, "Каналы и гистограммы", (13, 6))
    channels = [im.intensity(pic)] + pic.ch
    cmaps = ("gray", "Reds_r", "Greens_r", "Blues_r")
    for k, (values, name) in enumerate(zip(channels, NAMES)):
        ax = fig.add_subplot(2, 4, k + 1)
        ax.imshow(rows(values, pic.w), cmap=cmaps[k], vmin=0, vmax=255)
        ax.set_title(name)
        ax.axis("off")
        ax = fig.add_subplot(2, 4, k + 5)
        ax.bar(range(256), im.histogram(values), width=1, color=COLORS[k])
        m, s = im.mean_std(values)
        ax.set_title(f"μ = {m:.1f}, σ = {s:.1f}", fontsize=9)
        ax.set_xlim(0, 255)
    fig.tight_layout()
    canvas.draw()

def show_profile(root, pic, y=0):
    top, fig, canvas = plot_window(root, "Профиль яркости строки")
    ax = fig.add_subplot()
    row = tk.IntVar(value=y)

    def redraw(*_):
        ax.cla()
        for values, name, color in zip(im.row_profile(pic, row.get()), ("R", "G", "B", "Интенсивность"),
                                        ("red", "green", "blue", "black")):
            ax.plot(values, color=color, label=name, lw=2 if color == "black" else 0.8)
        ax.set(xlim=(0, pic.w - 1), ylim=(0, 255), xlabel="x", ylabel="значение",
               title=f"Строка y = {row.get()}")
        ax.legend(loc="upper right")
        canvas.draw_idle()

    ttk.Scale(top, from_=0, to=pic.h - 1, variable=row, orient=tk.HORIZONTAL,
              command=lambda v: (row.set(int(float(v))), redraw())).pack(fill=tk.X, padx=8, pady=4)
    redraw()

def show_contrast(root, pic):
    top, fig, canvas = plot_window(root, "Карта контрастности", (7, 6))
    bar = ttk.Frame(top, padding=6)
    bar.pack(fill=tk.X)
    method = tk.StringVar(value="4")
    size = tk.IntVar(value=5)
    for value, text in (("4", "4 соседа"), ("8", "8 соседей"), ("window", "СКО в окне")):
        ttk.Radiobutton(bar, text=text, value=value, variable=method).pack(side=tk.LEFT)
    ttk.Spinbox(bar, from_=3, to=31, increment=2, textvariable=size, width=4).pack(side=tk.LEFT)

    def build():
        m = method.get()
        values = im.contrast_map(pic, int(m) if m != "window" else m, size.get())
        fig.clf()
        ax = fig.add_subplot()
        img = ax.imshow(rows(values, pic.w), cmap="inferno")
        fig.colorbar(img, ax=ax, shrink=0.8)
        ax.set_title({"4": "Средняя |разность| с 4 соседями", "8": "Средняя |разность| с 8 соседями",
                      "window": f"СКО интенсивности в окне {size.get()}×{size.get()}"}[m])
        ax.axis("off")
        canvas.draw_idle()

    ttk.Button(bar, text="Построить", command=build).pack(side=tk.LEFT, padx=6)
    build()
