"""KDE Plasma (Wayland) backend: capture through KWin's ScreenShot2 D-Bus interface and
input through libei (KWin's EIS), so OpenDive can drive the real Wayland desktop instead of
only XWayland windows.

                KDE Plasma 6 on Wayland
capture         KWin ScreenShot2 CaptureArea over D-Bus (one output, logical coordinates)
mouse           libei via kwin-mcp's InputBackend (KWin EIS)
keyboard        libei, keys looked up in the user's layout through XWayland's keymap

Needs `pip install kwin-mcp` (it brings the libei client and dbus-python) and XWayland.
Pick it with `--backend kwin`; `--backend auto` uses it on a Plasma Wayland session when
kwin-mcp is installed.
"""
from __future__ import annotations

import os
import select
import subprocess
import sys
import threading
import time
from dataclasses import dataclass

# Byte order of the QImage formats KWin may send (little-endian)
_FORMATS = {4: "BGRX", 5: "BGRA", 6: "BGRA", 16: "RGBX", 17: "RGBA", 18: "RGBA"}


def wayland_kde() -> bool:
    return (sys.platform == "linux" and os.environ.get("XDG_SESSION_TYPE") == "wayland"
            and "KDE" in os.environ.get("XDG_CURRENT_DESKTOP", "").upper())


def available() -> tuple[bool, str]:
    """(usable, reason if not)."""
    if not wayland_kde():
        return False, "not a KDE Plasma Wayland session"
    try:
        import dbus  # noqa: F401
        import kwin_mcp.input  # noqa: F401
    except ImportError as e:
        return False, f"pip install kwin-mcp ({e.name} missing)"
    if not os.environ.get("DISPLAY"):
        return False, "XWayland (DISPLAY) is needed for the keyboard layout"
    return True, ""


@dataclass
class Output:
    name: str
    x: int
    y: int
    width: int
    height: int


def outputs() -> list[Output]:
    """KWin's outputs in logical coordinates."""
    from kwin_mcp.screenshot import query_topology
    topo = query_topology(os.environ.get("DBUS_SESSION_BUS_ADDRESS", ""))
    return [Output(o.name, round(o.x), round(o.y), round(o.width), round(o.height)) for o in topo.outputs]


def pick_output(name: str | None) -> Output:
    outs = outputs()
    if not outs:
        raise RuntimeError("KWin reports no outputs")
    if name:
        for o in outs:
            if o.name == name:
                return o
        raise RuntimeError(f"no output {name!r}; KWin has {', '.join(o.name for o in outs)}")
    return min(outs, key=lambda o: (o.x != 0 or o.y != 0, o.y, o.x))   # the one at the origin


class _Raw:
    """What ScreenStream reads from an mss grab: tightly packed BGRA bytes plus the size."""
    __slots__ = ("bgra", "width", "height")

    def __init__(self, bgra: bytes, width: int, height: int):
        self.bgra, self.width, self.height = bgra, width, height

    @property
    def size(self):
        return (self.width, self.height)


class KWinGrabber:
    """Grabs one output through org.kde.KWin.ScreenShot2.CaptureArea."""

    def __init__(self, output: Output):
        import dbus
        self.dbus = dbus
        self.output = output
        bus = dbus.SessionBus()
        self.iface = dbus.Interface(bus.get_object("org.kde.KWin", "/org/kde/KWin/ScreenShot2"),
                                    "org.kde.KWin.ScreenShot2")

    def grab(self) -> _Raw:
        import numpy as np
        r, w = os.pipe()
        chunks: list[bytes] = []

        def drain():
            try:
                while True:
                    ready, _, _ = select.select([r], [], [], 5.0)
                    if not ready:
                        break
                    b = os.read(r, 1 << 20)
                    if not b:
                        break
                    chunks.append(b)
            finally:
                os.close(r)

        t = threading.Thread(target=drain, daemon=True)
        t.start()
        o = self.output
        try:
            meta = self.iface.CaptureArea(o.x, o.y, self.dbus.UInt32(o.width), self.dbus.UInt32(o.height),
                                          {"include-cursor": self.dbus.Boolean(False),
                                           "native-resolution": self.dbus.Boolean(False)},
                                          self.dbus.types.UnixFd(w), timeout=5)
        finally:
            os.close(w)
        t.join(5)
        width, height, stride = int(meta["width"]), int(meta["height"]), int(meta["stride"])
        fmt = _FORMATS.get(int(meta.get("format", 6)))
        if fmt is None:
            raise RuntimeError(f"KWin ScreenShot2 sent unsupported image format {meta.get('format')}")
        data = b"".join(chunks)
        a = np.frombuffer(data, np.uint8)[: stride * height].reshape(height, stride)[:, : width * 4]
        a = a.reshape(height, width, 4)
        if fmt.startswith("RGB"):
            a = a[:, :, [2, 1, 0, 3]]
        return _Raw(np.ascontiguousarray(a).tobytes(), width, height)


class KWinMouse:
    """pynput.mouse.Controller's interface (position, click, press, release, scroll) over libei."""

    def __init__(self):
        from kwin_mcp.input import InputBackend, MouseButton
        self.MB = MouseButton
        self.b = InputBackend(os.environ.get("DBUS_SESSION_BUS_ADDRESS", ""))
        self._pos = (0, 0)

    def _btn(self, button):
        return getattr(self.MB, getattr(button, "name", str(button)).upper(), self.MB.LEFT)

    @property
    def position(self):
        return self._pos

    @position.setter
    def position(self, p):
        self._pos = (int(p[0]), int(p[1]))
        self.b.mouse_move(*self._pos)

    def click(self, button, count=1):
        self.b.mouse_click(*self._pos, self._btn(button), click_count=count)

    def press(self, button):
        self.b.mouse_button_down(*self._pos, self._btn(button))

    def release(self, button):
        self.b.mouse_button_up(*self._pos, self._btn(button))

    def scroll(self, dx, dy):
        # pynput: positive dy scrolls up; libei/kwin-mcp: positive delta scrolls down
        if dy:
            self.b.mouse_scroll(*self._pos, -int(dy), discrete=True)
        if dx:
            self.b.mouse_scroll(*self._pos, int(dx), horizontal=True, discrete=True)

    def close(self):
        self.b.close()


class KWinKeyboard:
    """Keyboard over libei. EIS sends evdev keycodes that KWin reads with the user's own
    layout, so each character is looked up in that layout through XWayland's keymap
    (which mirrors the compositor's): 'z' and ctrl+z land on the right key on a German
    layout, AltGr characters work. Characters the layout lacks are pasted via wl-copy."""

    MODS = {"ctrl": 29, "control": 29, "shift": 42, "alt": 56, "altgr": 100,
            "super": 125, "win": 125, "meta": 125, "cmd": 125, "logo": 125}
    SHIFT, ALTGR = 42, 100

    def __init__(self):
        from Xlib import XK, display
        from kwin_mcp.input import EISClient
        from .actions import KEY_ALIASES
        self.XK, self.aliases = XK, KEY_ALIASES
        self.d = display.Display()                       # XWayland, for the keymap only
        self.ei = EISClient(os.environ.get("DBUS_SESSION_BUS_ADDRESS", ""))

    def _tap(self, code: int, mods=()):
        for m in mods:
            self.ei.keyboard_key(m, 1)
        self.ei.keyboard_key(code, 1)
        self.ei.keyboard_key(code, 0)
        for m in reversed(mods):
            self.ei.keyboard_key(m, 0)
        time.sleep(0.004)

    def _lookup(self, keysym: int):
        """(evdev code, modifiers) for a keysym in the current layout, or None."""
        best = None
        for kc, idx in self.d.keysym_to_keycodes(keysym):
            mods = {0: (), 1: (self.SHIFT,), 4: (self.ALTGR,), 5: (self.ALTGR, self.SHIFT)}.get(idx)
            if mods is not None and (best is None or len(mods) < len(best[1])):
                best = (kc - 8, mods)
        return best

    def _keysym(self, ch: str) -> int:
        from .actions import char_keysym
        return char_keysym(ch)

    def text(self, s: str):
        for ch in s:
            hit = self._lookup(self._keysym(ch))
            if hit is None:
                self._paste(ch)
            else:
                self._tap(*hit)

    def _paste(self, s: str):
        subprocess.run(["wl-copy", "--", s], check=True, timeout=5)
        time.sleep(0.05)
        self.combo("ctrl+v")

    def char(self, ch: str):
        self.text(ch)

    def combo(self, combo: str):
        parts = [p for p in combo.replace(" ", "").split("+") if p]
        mods = [self.MODS[p.lower()] for p in parts if p.lower() in self.MODS]
        keys = [p for p in parts if p.lower() not in self.MODS]
        if not keys:                                    # a lone modifier, e.g. "super"
            self._tap(mods[-1], mods[:-1])
            return
        for k in keys:
            name = self.aliases.get(k.lower(), k)
            ks = self.XK.string_to_keysym(name) if len(name) > 1 else self._keysym(name.lower())
            hit = self._lookup(ks) if ks else None
            if hit is None:
                raise ValueError(f"unknown key {k!r}")
            code, extra = hit
            self._tap(code, mods + [m for m in extra if m not in mods])

    def close(self):
        self.ei.close()
