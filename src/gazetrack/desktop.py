"""Work mode: a ring follows the gaze on top of everything while the computer is used as usual, and every left click is a live
label (the user is taken to be looking where they click). Windows only. A click is stored as the face landmarks of the frames
before it and its position on screen: no image, no window title, no key."""
from __future__ import annotations

import ctypes
import threading
import time
import tkinter as tk
from collections import deque
from ctypes import wintypes

import numpy as np

from gazetrack.continuous import learn_click

VK_LBUTTON = 0x01
GWL_EXSTYLE = -20
CLICK_THROUGH = 0x80000 | 0x20 | 0x80 | 0x08000000  # layered, lets the mouse through, not in the taskbar, never takes the focus
RING = 60  # px
DOUBLE_CLICK_S = 1.0  # a second click this soon is the same look
FLASH_S = 0.6  # the ring says what became of a click: white learned, red not
user32 = ctypes.windll.user32


def watch_clicks(clicks: deque, stop: threading.Event) -> None:
    """Appends (time, x, y) for every left button press anywhere. Polled: a mouse hook would need a message loop of its own."""
    point, down = wintypes.POINT(), True  # True: a button already held is not a new click
    while not stop.is_set():
        pressed = bool(user32.GetAsyncKeyState(VK_LBUTTON) & 0x8000)
        if pressed and not down and user32.GetCursorPos(ctypes.byref(point)):
            clicks.append((time.perf_counter(), point.x, point.y))
        down = pressed
        stop.wait(0.01)


def follow(cam, tracker, screen, origin, learning) -> None:
    """Runs until its small window is closed. `origin`: top-left corner of the calibrated monitor on the desktop."""
    root = tk.Tk()
    root.title("Suivi du regard")
    root.attributes("-topmost", True)
    root.geometry(f"+{origin[0] + screen[0] - 560}+{origin[1] + screen[1] - 300}")
    status = tk.StringVar(master=root)
    tk.Label(root, textvariable=status, justify="left", anchor="w", width=48, padx=12, pady=8).pack()
    closed = threading.Event()
    root.protocol("WM_DELETE_WINDOW", closed.set)

    ring = tk.Toplevel(root)
    ring.overrideredirect(True)
    ring.attributes("-topmost", True)
    ring.attributes("-transparentcolor", "black")
    ring.attributes("-alpha", 0.7)
    canvas = tk.Canvas(ring, width=RING, height=RING, bg="black", highlightthickness=0)
    oval = canvas.create_oval(4, 4, RING - 4, RING - 4, width=5, outline="lime", state="hidden")
    canvas.pack()
    root.update()
    hwnd, panel = user32.GetParent(ring.winfo_id()), user32.GetParent(root.winfo_id())
    user32.SetWindowLongW(hwnd, GWL_EXSTYLE, user32.GetWindowLongW(hwnd, GWL_EXSTYLE) | CLICK_THROUGH)

    clicks, stop, recent = deque(), threading.Event(), deque(maxlen=60)
    idx, fps, last_t, last_click, flash_until, learned, message = -1, 0.0, time.perf_counter(), -np.inf, 0.0, 0, ""
    learning.checkpoint()  # one checkpoint for the whole work session, so the state before it stays in the resume menu
    every, learning.every = learning.every, np.inf  # nothing is lost on a crash: the latest state replays the dataset
    threading.Thread(target=watch_clicks, args=(clicks, stop), daemon=True).start()
    user32.ShowCursor(True)  # the demo hides it over its own windows
    try:
        while not closed.is_set():
            frame, t, idx, _ = cam.read_timed(idx)
            est = tracker.estimate(frame)
            now = time.perf_counter()
            fps, last_t = 0.9 * fps + 0.1 / max(now - last_t, 1e-6), now
            if est and not est.blinking:
                recent.append((t, idx, tracker.features, learning.model.last_values))
            while clicks:
                t_click, x, y = clicks.popleft()
                rect = wintypes.RECT()
                user32.GetWindowRect(panel, ctypes.byref(rect))
                on_panel = rect.left <= x < rect.right and rect.top <= y < rect.bottom
                x, y = x - origin[0], y - origin[1]
                if on_panel or not (0 <= x < screen[0] and 0 <= y < screen[1]) or t_click - last_click < DOUBLE_CLICK_S:
                    continue
                last_click = t_click
                ok, message = learn_click(learning, recent, (x, y), t_click, "desktop")
                learned += ok
                canvas.itemconfig(oval, outline="white" if ok else "red")
                flash_until = now + FLASH_S
            if now >= flash_until:
                canvas.itemconfig(oval, outline="lime")
            canvas.itemconfig(oval, state="normal" if est else "hidden")
            if est:
                ring.geometry(f"+{int(est.x) + origin[0] - RING // 2}+{int(est.y) + origin[1] - RING // 2}")
            status.set(f"Suivi actif ({fps:.0f} i/s)   -   clics appris : {learned}\n{message}\n"
                       "Fermez cette fenetre pour revenir a la demo.")
            root.update()
    finally:
        stop.set()
        root.destroy()
        user32.ShowCursor(False)
        learning.every = every
        learning.checkpoint()
