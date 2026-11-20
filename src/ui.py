import tkinter as tk
from tkinter import ttk

OK_COLOR = "#1a7f37"
BAD_COLOR = "#c62828"
MONO_FONT = ("Consolas", 9)

def side_panel(parent, padding=8):
    panel = ttk.Frame(parent, padding=padding)
    panel.pack(side=tk.RIGHT, fill=tk.Y)
    return panel
