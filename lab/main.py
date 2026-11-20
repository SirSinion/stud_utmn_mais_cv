import random
import tkinter as tk
from tkinter import filedialog, ttk

from PIL import Image, ImageTk

from src.app import run
from src.ui import BAD_COLOR, MONO_FONT, OK_COLOR, side_panel

from . import imgmath as im
from . import picture_io
from . import windows

WIN = 11
ZOOM = 12
UNIFORM_STD = 10

def demo_picture(w=320, h=240):
    ch = [[0] * (w * h) for _ in range(3)]
    for y in range(h):
        for x in range(w):
            i = y * w + x
            if x < w // 2:
                rgb = (x * 255 // (w // 2), y * 255 // h, 128)
            elif y < h // 2:
                rgb = (220, 60, 40) if (x // 40 + y // 40) % 2 else (40, 90, 200)
            else:
                n = random.randint(-60, 60)
                rgb = (120 + n, 160 + n, 90 + n)
            for k in range(3):
                ch[k][i] = im.clamp(rgb[k])
    return im.Picture(w, h, ch)

class App:
    def __init__(self, root):
        self.root = root
        self.original = self.pic = demo_picture()

        bar = ttk.Frame(root, padding=4)
        bar.pack(fill=tk.X)
        for text, cmd in (("Открыть…", self.open), ("Сохранить…", self.save), ("Сброс", self.reset),
                          ("Каналы и гистограммы", lambda: windows.show_channels(root, self.pic)),
                          ("Профиль строки", lambda: windows.show_profile(root, self.pic, self.mouse[1])),
                          ("Карта контрастности", lambda: windows.show_contrast(root, self.pic))):
            ttk.Button(bar, text=text, command=cmd).pack(side=tk.LEFT, padx=2)

        self.canvas = tk.Canvas(root, background="#333", highlightthickness=0)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.canvas.bind("<Motion>", self.on_move)
        self.mouse = (0, 0)

        panel = side_panel(root, padding=8)
        self.info = ttk.Label(panel, font=MONO_FONT, justify=tk.LEFT)
        self.info.pack(anchor="w")
        self.zoom = tk.Canvas(panel, width=WIN * ZOOM, height=WIN * ZOOM, highlightthickness=1)
        self.zoom.pack(pady=4)
        self.hist = tk.Canvas(panel, width=256, height=70, background="white", highlightthickness=1)
        self.hist.pack()
        self.verdict = ttk.Label(panel, font=("Segoe UI", 10, "bold"))
        self.verdict.pack(pady=2)
        ttk.Label(panel, foreground="gray", wraplength=270, justify=tk.LEFT, text=(
            f"Однородное окно: гистограмма узкая, с одним пиком, σ < {UNIFORM_STD} — значения почти "
            "равны μ. Неоднородное: гистограмма широкая или с несколькими пиками, σ велико — "
            "в окне граница объектов, текстура или шум.")).pack(anchor="w")

        self.build_editor(panel)
        self.show()

    def build_editor(self, panel):
        box = ttk.LabelFrame(panel, text="Редактирование", padding=6)
        box.pack(fill=tk.X, pady=8)
        self.channel = tk.StringVar(value="Все")
        self.pair = tk.StringVar(value="R↔G")
        sel = {"Все": (0, 1, 2), "R": (0,), "G": (1,), "B": (2,)}
        pairs = {"R↔G": (0, 1), "R↔B": (0, 2), "G↔B": (1, 2)}

        row = ttk.Frame(box)
        row.pack(fill=tk.X)
        ttk.Label(row, text="Канал:").pack(side=tk.LEFT)
        ttk.Combobox(row, textvariable=self.channel, values=list(sel), width=5, state="readonly").pack(side=tk.LEFT)
        ttk.Combobox(row, textvariable=self.pair, values=list(pairs), width=5, state="readonly").pack(side=tk.RIGHT)
        ttk.Label(row, text="Обмен:").pack(side=tk.RIGHT)

        actions = (
            ("Ярче", lambda p: im.brightness(p, 20, sel[self.channel.get()])),
            ("Темнее", lambda p: im.brightness(p, -20, sel[self.channel.get()])),
            ("Контраст +", lambda p: im.contrast(p, 1.2)),
            ("Контраст −", lambda p: im.contrast(p, 1 / 1.2)),
            ("Негатив", lambda p: im.negative(p, sel[self.channel.get()])),
            ("Обменять", lambda p: im.swap(p, *pairs[self.pair.get()])),
            ("Отразить ↔", lambda p: im.flip(p, True)),
            ("Отразить ↕", lambda p: im.flip(p, False)),
            ("Размытие 4", lambda p: im.blur(p, 4)),
            ("Размытие 8", lambda p: im.blur(p, 8)),
            ("Сепия", im.sepia),
        )
        grid = ttk.Frame(box)
        grid.pack(fill=tk.X, pady=4)
        for k, (text, f) in enumerate(actions):
            ttk.Button(grid, text=text, command=lambda f=f: self.edit(f)).grid(
                row=k // 2, column=k % 2, sticky="ew", padx=1, pady=1)
        grid.columnconfigure((0, 1), weight=1)

    def edit(self, f):
        self.root.config(cursor="watch")
        self.root.update()
        self.pic = f(self.pic)
        self.root.config(cursor="")
        self.show()

    def reset(self):
        self.pic = self.original
        self.show()

    def open(self):
        path = filedialog.askopenfilename(filetypes=[("Изображения", "*.png *.bmp *.tif *.tiff"), ("Все", "*.*")])
        if path:
            self.original = self.pic = picture_io.load(path)
            self.show()

    def save(self):
        path = filedialog.asksaveasfilename(defaultextension=".png",
                                            filetypes=[("PNG", "*.png"), ("BMP", "*.bmp"), ("TIFF", "*.tif")])
        if path:
            picture_io.save(self.pic, path)

    def show(self):
        p = self.pic
        self.values = im.intensity(p)
        self.scale = max(1, 640 // max(p.w, p.h))
        img = picture_io.to_pil(p).resize((p.w * self.scale, p.h * self.scale), Image.NEAREST)
        self.photo = ImageTk.PhotoImage(img)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo)
        self.frame = self.canvas.create_rectangle(0, 0, 0, 0, outline="yellow")
        self.update_window(*self.mouse)

    def on_move(self, event):
        x, y = event.x // self.scale, event.y // self.scale
        if 0 <= x < self.pic.w and 0 <= y < self.pic.h:
            self.mouse = (x, y)
            self.update_window(x, y)

    def update_window(self, x, y):
        p, s, r = self.pic, self.scale, WIN // 2
        x, y = min(x, p.w - 1), min(y, p.h - 1)
        self.canvas.coords(self.frame, (x - r - 1) * s, (y - r - 1) * s, (x + r + 2) * s, (y + r + 2) * s)

        win = im.window(self.values, p.w, p.h, x, y, WIN)
        m, sd = im.mean_std(win)
        rgb = p.pixel(x, y)
        self.info.config(text=f"p = ({x}, {y})\nRGB = {rgb}\nI(p) = (R+G+B)/3 = {sum(rgb) / 3:.1f}\n"
                              f"μW = {m:.2f}\nσW = {sd:.2f}")
        uniform = sd < UNIFORM_STD
        self.verdict.config(text="Окно однородное" if uniform else "Окно неоднородное",
                            foreground=OK_COLOR if uniform else BAD_COLOR)

        self.zoom.delete("all")
        for j in range(WIN):
            for i in range(WIN):
                px, py = x - r + i, y - r + j
                if 0 <= px < p.w and 0 <= py < p.h:
                    color = "#%02x%02x%02x" % p.pixel(px, py)
                    self.zoom.create_rectangle(i * ZOOM, j * ZOOM, (i + 1) * ZOOM, (j + 1) * ZOOM,
                                               fill=color, outline="")
        self.zoom.create_rectangle(r * ZOOM, r * ZOOM, (r + 1) * ZOOM, (r + 1) * ZOOM, outline="yellow")

        bins = [0] * 32
        for v in win:
            bins[min(31, int(v) // 8)] += 1
        top = max(bins)
        self.hist.delete("all")
        for k, c in enumerate(bins):
            self.hist.create_rectangle(k * 8, 70 - 66 * c / top, k * 8 + 7, 70, fill="#555", outline="")
        self.hist.create_line(m, 0, m, 70, fill="red")

def main():
    run(App, "Статистика по изображению", "1100x760")

if __name__ == "__main__":
    main()
