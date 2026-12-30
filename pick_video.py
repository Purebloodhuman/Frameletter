import ctypes
import sys
import tkinter as tk
from tkinter import filedialog

# The native dialog inherits its creating thread's DPI mode. Set it before
# creating the Tk owner so Windows draws both at the monitor's native scale.
set_dpi_context = ctypes.windll.user32.SetThreadDpiAwarenessContext
set_dpi_context.argtypes = [ctypes.c_void_p]
set_dpi_context.restype = ctypes.c_void_p
set_dpi_context(-4)  # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2

root = tk.Tk()
root.withdraw()
root.attributes("-topmost", True)
path = filedialog.askopenfilename(
    parent=root,
    title="Open video in Frameletter",
    filetypes=[
        ("Video files", "*.mp4 *.mkv *.mov *.m4v *.webm *.avi *.ts"),
        ("All files", "*.*"),
    ],
)
sys.stdout.buffer.write(path.encode("utf-8"))
root.destroy()
