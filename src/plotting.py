import tkinter as tk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

def make_figure(parent, figsize=(10, 6), side=tk.BOTTOM):
    fig = Figure(figsize=figsize)
    canvas = FigureCanvasTkAgg(fig, master=parent)
    canvas.get_tk_widget().pack(side=side, fill=tk.BOTH, expand=True)
    return fig, canvas

def make_plot(parent, projection=None, figsize=(6, 6)):
    fig, canvas = make_figure(parent, figsize, side=tk.LEFT)
    ax = fig.add_subplot(projection=projection)
    return ax, canvas

def plot_window(parent, title, figsize=(10, 6)):
    top = tk.Toplevel(parent)
    top.title(title)
    fig, canvas = make_figure(top, figsize)
    return top, fig, canvas
