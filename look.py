"""The sidebar's parts: soft rounded buttons, strips of choices, switches and sections."""
import tkinter as tk
from tkinter import font as tkfont

import numpy as np

_made = {}


def rgb(w, color):
    return tuple(v // 257 for v in w.winfo_rgb(color))


def rounded(w, width, height, radius, fill, back, corners=(1, 1, 1, 1)):
    """A picture of a rounded box with smooth edges. corners: top left, top right, bottom
    right, bottom left."""
    width, height = max(2, int(width)), max(2, int(height))
    radius = min(radius, width // 2, height // 2)
    key = (str(w.winfo_toplevel()), width, height, radius, fill, back, corners)
    if key in _made:
        return _made[key]
    cover = np.ones((height, width), np.float32)
    if radius > 0:
        a = np.arange(radius) + 0.5
        d = np.hypot(radius - a[:, None], radius - a[None, :])
        q = np.clip(radius - d + 0.5, 0, 1)
        r = radius
        for on, ys, xs, c in ((corners[0], slice(0, r), slice(0, r), q),
                              (corners[1], slice(0, r), slice(width - r, width), q[:, ::-1]),
                              (corners[2], slice(height - r, height), slice(width - r, width),
                               q[::-1, ::-1]),
                              (corners[3], slice(height - r, height), slice(0, r), q[::-1])):
            if on:
                cover[ys, xs] = c
    f, b = np.array(rgb(w, fill), float), np.array(rgb(w, back), float)
    px = (b + (f - b) * cover[..., None] + 0.5).astype(np.uint8)
    if len(_made) > 600:
        _made.clear()
    _made[key] = tk.PhotoImage(master=w, format="ppm",
                               data=b"P6 %d %d 255 " % (width, height) + px.tobytes())
    return _made[key]


class Btn(tk.Canvas):
    """A rounded button. Works like a tk.Button for text, state, bg, fg and command."""
    MINE = {"text", "state", "bg", "fg", "command", "padx", "pady", "width", "detail", "mark",
            "corners"}

    def __init__(self, parent, text="", command=None, bg="#2a313c", fg="white", hover="#364050",
                 font=("Segoe UI", 10), padx=12, pady=7, radius=8, anchor="center", var=None):
        super().__init__(parent, highlightthickness=0, bd=0, cursor="hand2", takefocus=0,
                         bg=parent["bg"])
        self.o = dict(text=text, state="normal", bg=bg, fg=fg, command=command, padx=padx,
                      pady=pady, width=0, detail="", mark="", corners=(1, 1, 1, 1))
        self.hover, self.radius, self.anchor, self.over = hover, radius, anchor, False
        self.font = tkfont.Font(root=self, font=font)
        self.small = tkfont.Font(root=self, font=("Segoe UI", 9))
        self.base = bg
        self.shown = None
        self._size()
        self.bind("<Configure>", lambda _e: self.draw())
        self.bind("<Enter>", lambda _e: self._over(True))
        self.bind("<Leave>", lambda _e: self._over(False))
        self.bind("<ButtonRelease-1>", self._click)
        if var is not None:
            var.trace_add("write", lambda *_a: self.configure(text=var.get()))
            self.o["text"] = var.get()

    def configure(self, cnf=None, **kw):
        kw = {**(cnf or {}), **kw}
        mine = {k: kw.pop(k) for k in list(kw) if k in self.MINE}
        if kw:
            super().configure(**kw)
        if mine:
            self.o.update(mine)
            if {"text", "padx", "pady", "width"} & set(mine):
                self._size()
            self.draw()
    config = configure

    def cget(self, key):
        return self.o[key] if key in self.MINE else super().cget(key)
    __getitem__ = cget

    def __setitem__(self, key, value):
        self.configure(**{key: value})

    def _size(self):
        w = max(self.font.measure(self.o["text"]), self.font.measure("0") * self.o["width"])
        super().configure(width=min(w, 420) + 2 * self.o["padx"],
                          height=self.font.metrics("linespace") + 2 * self.o["pady"])

    def _over(self, on):
        self.over = on
        self.draw()

    def _click(self, e):
        if (self.o["state"] != "disabled" and self.o["command"]
                and 0 <= e.x < self.winfo_width() and 0 <= e.y < self.winfo_height()):
            self.o["command"]()

    def _cut(self, text, room, font):
        if font.measure(text) <= room:
            return text
        while text and font.measure(text + "\u2026") > room:
            text = text[:-1]
        return text + "\u2026"

    def draw(self):
        w, h, o = self.winfo_width(), self.winfo_height(), self.o
        if w < 4 or h < 4:
            return
        off = o["state"] == "disabled"
        back = self.master["bg"]
        fill = self.hover if self.over and not off and self.hover else o["bg"]
        now = (w, h, off, back, fill, *map(str, o.values()))
        if now == self.shown:
            return
        self.shown = now
        self.delete("all")
        super().configure(bg=back, cursor="" if off else "hand2")
        self.pic = rounded(self, w, h, self.radius, fill, back, tuple(o["corners"]))
        self.create_image(0, 0, image=self.pic, anchor="nw")
        ink = "#6b7480" if off else o["fg"]
        right = w - o["padx"]
        if o["mark"]:
            self.create_text(right, h // 2, text=o["mark"], anchor="e", fill="#8b95a5",
                             font=self.small)
            right -= self.small.measure(o["mark"]) + 8
        if self.anchor == "w":
            text = self._cut(o["text"], right - o["padx"], self.font)
            self.create_text(o["padx"], h // 2, text=text, anchor="w", fill=ink, font=self.font)
            if o["detail"]:
                room = right - o["padx"] - self.font.measure(text) - 14
                self.create_text(right, h // 2, anchor="e", fill="#8b95a5", font=self.small,
                                 text=self._cut(o["detail"], room, self.small))
        else:
            self.create_text(w // 2, h // 2, fill=ink, font=self.font,
                             text=self._cut(o["text"], w - 8, self.font))


class Choices(tk.Canvas):
    """A strip where one of a few names is picked."""

    def __init__(self, parent, names, command, key="#2a313c", on="#2563eb", hover="#364050"):
        super().__init__(parent, highlightthickness=0, bd=0, cursor="hand2", bg=parent["bg"],
                         width=10)
        self.names, self.command = list(names), command
        self.key, self.on, self.hover = key, on, hover
        self.picked = self.over = None
        self.font = tkfont.Font(root=self, font=("Segoe UI", 10))
        self.h = self.font.metrics("linespace") + 14
        super().configure(height=self.h)
        self.bind("<Configure>", lambda _e: self.draw())
        self.bind("<Motion>", lambda e: self._move(self._at(e.x)))
        self.bind("<Leave>", lambda _e: self._move(None))
        self.bind("<ButtonRelease-1>", self._click)

    def _at(self, x):
        return self.names[max(0, min(len(self.names) - 1,
                                     x * len(self.names) // max(1, self.winfo_width())))]

    def _move(self, name):
        if name != self.over:
            self.over = name
            self.draw()

    def _click(self, e):
        if 0 <= e.x < self.winfo_width() and 0 <= e.y < self.winfo_height():
            self.command(self._at(e.x))

    def select(self, name):
        self.picked = name
        self.draw()

    def draw(self):
        w, h, n = self.winfo_width(), self.h, len(self.names)
        if w < 20:
            return
        self.delete("all")
        self.pics = [rounded(self, w, h, 8, self.key, self.master["bg"])]
        self.create_image(0, 0, image=self.pics[0], anchor="nw")
        for i, name in enumerate(self.names):
            a, b = i * w // n, (i + 1) * w // n
            color = self.on if name == self.picked else self.hover if name == self.over else None
            if color:
                self.pics.append(rounded(self, b - a - 6, h - 6, 6, color, self.key))
                self.create_image(a + 3, 3, image=self.pics[-1], anchor="nw")
            self.create_text((a + b) // 2, h // 2, text=name, font=self.font,
                             fill="white" if name == self.picked else "#d5dae2")


class Switch(tk.Canvas):
    """An on/off switch."""

    def __init__(self, parent, on="#2563eb"):
        super().__init__(parent, width=38, height=22, highlightthickness=0, bd=0,
                         bg=parent["bg"], cursor="hand2")
        self.on = on

    def show(self, on):
        self.delete("all")
        color = self.on if on else "#4b5563"
        self.pics = (rounded(self, 38, 22, 11, color, self.master["bg"]),
                     rounded(self, 16, 16, 8, "#ffffff", color))
        self.create_image(0, 0, image=self.pics[0], anchor="nw")
        self.create_image(19 if on else 3, 3, image=self.pics[1], anchor="nw")


class Section:
    """A heading in capitals that opens and closes. Opening one closes the others."""

    def __init__(self, parent, title, card, hover, group, pad=16):
        self.group = group
        group.append(self)
        self.box = tk.Frame(parent, bg=parent["bg"])
        self.box.pack(fill="x", pady=(0, 8))
        self.head = Btn(self.box, title.upper(), self.flip, card, "#e8eaee", hover,
                        ("Segoe UI", 10, "bold"), padx=pad, pady=11, radius=10, anchor="w")
        self.head.pack(fill="x")
        self.under = tk.Frame(self.box, bg=card)
        self.body = tk.Frame(self.under, bg=card, padx=pad)
        self.body.pack(fill="x")
        self.foot = tk.Canvas(self.under, height=14, highlightthickness=0, bd=0,
                              bg=parent["bg"], width=10)
        self.foot.pack(fill="x")
        self.foot.bind("<Configure>", self._foot)
        self.card, self.open = card, False
        self.show(False)

    def _foot(self, e):
        self.pic = rounded(self.foot, e.width, 14, 10, self.card, self.box["bg"], (0, 0, 1, 1))
        self.foot.delete("all")
        self.foot.create_image(0, 0, image=self.pic, anchor="nw")

    def flip(self):
        self.show(not self.open)

    def show(self, on):
        if on:
            for other in self.group:
                if other is not self and other.open:
                    other.show(False)
        self.open = on
        self.head.configure(mark="\u25be" if on else "\u25b8",
                            corners=(1, 1, 0, 0) if on else (1, 1, 1, 1))
        if on:
            self.under.pack(fill="x")
        else:
            self.under.pack_forget()

    def note(self, text):
        """A few words at the right of the heading."""
        if self.head["detail"] != text:
            self.head.configure(detail=text)
