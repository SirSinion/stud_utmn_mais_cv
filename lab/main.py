import tkinter as tk
from tkinter import ttk

from src.app import run

from .quiz import QuizTab
from .transform_tab import TransformTab

def build(root):
    tabs = ttk.Notebook(root)
    tabs.pack(fill=tk.BOTH, expand=True)
    tabs.add(QuizTab(tabs), text="Режим 1. Угадай систему")
    tabs.add(TransformTab(tabs, 2), text="Режим 2. 2D")
    tabs.add(TransformTab(tabs, 3), text="Режим 3. 3D")

def main():
    run(build, "Правая и левая системы координат", "1150x740")

if __name__ == "__main__":
    main()
