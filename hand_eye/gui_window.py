"""Lightweight Tkinter + PIL.ImageTk video window (works with opencv-python-headless)."""
from __future__ import annotations

from collections import deque
import tkinter as tk
import cv2
from PIL import Image, ImageTk


class TkVideoWindow:
    """Drop-in replacement for cv2.imshow + cv2.waitKey + mouse callback + clickable buttons."""

    def __init__(self, title: str, width: int = 640, height: int = 480, buttons: list[tuple[str, str]] | None = None):
        self.root = tk.Tk()
        self.root.title(title)
        self.root.configure(bg="#1e1e1e")
        self.closed = False
        self._keys: deque[str] = deque()
        self._clicks: deque[tuple[int, int]] = deque()
        self._photo = None

        self.canvas = tk.Canvas(
            self.root, width=width, height=height, bg="#000000", highlightthickness=0
        )
        self.canvas.pack(padx=6, pady=(6, 4))
        self._img_id = self.canvas.create_image(0, 0, anchor=tk.NW)

        self.info_var = tk.StringVar(value="")
        self.info_label = tk.Label(
            self.root,
            textvariable=self.info_var,
            fg="#e6e6e6",
            bg="#1e1e1e",
            font=("Microsoft YaHei UI", 10),
            anchor="w",
            justify="left",
        )
        self.info_label.pack(fill=tk.X, padx=10, pady=(0, 4))

        if buttons:
            btn_frame = tk.Frame(self.root, bg="#1e1e1e")
            btn_frame.pack(fill=tk.X, padx=8, pady=(0, 8))
            for label, key_char in buttons:
                b = tk.Button(
                    btn_frame,
                    text=label,
                    command=lambda k=key_char: self._keys.append(k),
                    bg="#333333",
                    fg="#ffffff",
                    activebackground="#4c8bf5",
                    activeforeground="#ffffff",
                    font=("Microsoft YaHei UI", 10, "bold"),
                    padx=10,
                    pady=4,
                    relief=tk.FLAT,
                )
                b.pack(side=tk.LEFT, padx=4)

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.bind("<Key>", self._on_key)
        self.canvas.bind("<Button-1>", self._on_click)

        # Bring window cleanly to front on Windows
        self.root.lift()
        self.root.attributes("-topmost", True)
        self.root.after(400, lambda: self.root.attributes("-topmost", False))
        self.root.focus_force()

    def _on_close(self):
        self.closed = True

    def _on_key(self, event):
        ks = (event.keysym or "").lower()
        if ks == "escape":
            self._keys.append("q")
        elif ks == "space":
            self._keys.append(" ")
        elif len(ks) == 1 and ks.isascii():
            self._keys.append(ks)
        elif event.char:
            self._keys.append(event.char.lower())

    def _on_click(self, event):
        self._clicks.append((int(event.x), int(event.y)))

    def show(self, bgr_frame, status_text: str | None = None):
        if self.closed:
            return
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        self._photo = ImageTk.PhotoImage(image=pil_img)
        self.canvas.itemconfig(self._img_id, image=self._photo)
        if status_text is not None:
            self.info_var.set(status_text)
        try:
            self.root.update_idletasks()
            self.root.update()
        except tk.TclError:
            self.closed = True

    def poll_key(self) -> str | None:
        return self._keys.popleft() if self._keys else None

    def poll_click(self) -> tuple[int, int] | None:
        return self._clicks.popleft() if self._clicks else None

    def close(self):
        if not self.closed:
            self.closed = True
        try:
            self.root.destroy()
        except Exception:
            pass
