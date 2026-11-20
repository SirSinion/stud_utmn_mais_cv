import tkinter as tk

def create_root(title, geometry):
    root = tk.Tk()
    root.title(title)
    root.geometry(geometry)
    root.protocol("WM_DELETE_WINDOW", lambda: (root.quit(), root.destroy()))
    return root

def run(build, title, geometry):
    root = create_root(title, geometry)
    build(root)
    root.mainloop()
