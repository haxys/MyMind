"""Global push-to-talk shortcut.

Structure (Strategy pattern): a `ChordTracker` turns raw key events into "shortcut down/up", and one
interceptor per platform feeds it:

- `DarwinInterceptor`: a Quartz event tap (pynput's `darwin_intercept`). Consumes the shortcut.
  Needs Accessibility (or Input Monitoring) permission.
- `WindowsInterceptor`: a low-level keyboard hook (pynput's `win32_event_filter`). Consumes the shortcut.
- `GenericDetector`: plain key callbacks (Linux/X11). Detects but cannot consume. Wayland blocks global
  key listening entirely; bind a desktop shortcut to `mymind-client toggle` there.

Consuming matters: otherwise Ctrl+Shift+Space would, for example, also type a non-breaking space in Word.
The OS APIs are injected, so the platform logic is unit-tested without the platform.
"""

from __future__ import annotations

import logging
import os
import platform
import subprocess
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from types import ModuleType
from typing import Any, Protocol

log = logging.getLogger(__name__)

MODIFIERS = frozenset({"cmd", "ctrl", "shift", "alt"})
_ALIASES = {
    "command": "cmd", "super": "cmd", "win": "cmd", "meta": "cmd", "control": "ctrl",
    "option": "alt", "opt": "alt", "spacebar": "space", "esc": "escape", "enter": "return",
}  # fmt: skip

# macOS virtual keycodes
MAC_KEYCODES = {
    "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": 9, "b": 11, "q": 12,
    "w": 13, "e": 14, "r": 15, "y": 16, "t": 17, "1": 18, "2": 19, "3": 20, "4": 21, "6": 22, "5": 23,
    "9": 25, "7": 26, "8": 28, "0": 29, "o": 31, "u": 32, "i": 34, "p": 35, "return": 36, "l": 37,
    "j": 38, "'": 39, "k": 40, ";": 41, ",": 43, "/": 44, "n": 45, "m": 46, ".": 47, "tab": 48,
    "space": 49, "`": 50, "escape": 53,
    "f1": 122, "f2": 120, "f3": 99, "f4": 118, "f5": 96, "f6": 97, "f7": 98, "f8": 100, "f9": 101,
    "f10": 109, "f11": 103, "f12": 111, "f13": 105, "f14": 107, "f15": 113, "f16": 106, "f17": 64,
    "f18": 79, "f19": 80,
}  # fmt: skip

# Windows virtual-key codes for modifiers: GetAsyncKeyState takes the generic code; the low-level hook
# reports the left/right-specific ones.
WIN_MODIFIER_VK = {"ctrl": 0x11, "shift": 0x10, "alt": 0x12, "cmd": 0x5B}
WIN_MODIFIER_SIDES = {"ctrl": (0xA2, 0xA3), "shift": (0xA0, 0xA1), "alt": (0xA4, 0xA5), "cmd": (0x5B, 0x5C)}
WM_KEYDOWN, WM_KEYUP, WM_SYSKEYDOWN, WM_SYSKEYUP = 0x100, 0x101, 0x104, 0x105
KEY_HELD = 0x8000


def windows_vk(key: str) -> int | None:
    if len(key) == 1 and key.isalnum():
        return ord(key.upper())
    if key.startswith("f") and key[1:].isdigit() and 1 <= int(key[1:]) <= 24:
        return 0x70 + int(key[1:]) - 1
    return {"space": 0x20, "return": 0x0D, "tab": 0x09, "escape": 0x1B, "`": 0xC0, ";": 0xBA,
            "'": 0xDE, ",": 0xBC, ".": 0xBE, "/": 0xBF}.get(key)  # fmt: skip


@dataclass(frozen=True)
class Shortcut:
    modifiers: frozenset[str]
    key: str

    @classmethod
    def parse(cls, text: str) -> Shortcut:
        parts = [_ALIASES.get(p.strip().lower(), p.strip().lower()) for p in text.split("+") if p.strip()]
        keys = [p for p in parts if p not in MODIFIERS]
        if len(keys) != 1:
            raise ValueError(f"shortcut needs exactly one non-modifier key: {text!r}")
        key = keys[0]
        if key not in MAC_KEYCODES and windows_vk(key) is None:
            raise ValueError(f"unsupported key {key!r}")
        return cls(frozenset(p for p in parts if p in MODIFIERS), key)

    def __str__(self) -> str:
        return "+".join([m for m in ("ctrl", "alt", "shift", "cmd") if m in self.modifiers] + [self.key])


def _in_thread(fn: Callable[[], None]) -> None:
    threading.Thread(target=fn, daemon=True).start()  # never block the OS keyboard hook


class ChordTracker:
    """Reports each press and release of the whole shortcut exactly once (key auto-repeat is ignored)."""

    def __init__(
        self,
        on_down: Callable[[], None],
        on_up: Callable[[], None],
        dispatch: Callable[[Callable[[], None]], None] = _in_thread,
    ):
        self._on_down, self._on_up, self._dispatch = on_down, on_up, dispatch
        self._held = False
        self._lock = threading.Lock()
        self.paused = False

    @property
    def held(self) -> bool:
        return self._held

    def down(self) -> None:
        if self._transition(held=True) and not self.paused:
            self._dispatch(self._on_down)

    def up(self) -> None:
        if self._transition(held=False) and not self.paused:
            self._dispatch(self._on_up)

    def _transition(self, *, held: bool) -> bool:
        with self._lock:
            changed = self._held != held
            self._held = held
            return changed


class DarwinInterceptor:
    consumes = True

    def __init__(self, shortcut: Shortcut, tracker: ChordTracker, quartz: Any = None):
        self.shortcut, self.tracker = shortcut, tracker
        self.q = quartz or _import_quartz()
        self.keycode = MAC_KEYCODES[shortcut.key]
        masks = {"cmd": self.q.kCGEventFlagMaskCommand, "shift": self.q.kCGEventFlagMaskShift,
                 "ctrl": self.q.kCGEventFlagMaskControl, "alt": self.q.kCGEventFlagMaskAlternate}  # fmt: skip
        self.required = [masks[m] for m in shortcut.modifiers]
        self._swallowing = False

    def _modifiers_held(self, event: Any) -> bool:
        flags = self.q.CGEventGetFlags(event)
        return all(flags & mask for mask in self.required)

    def intercept(self, event_type: int, event: Any) -> Any:
        """Return the event to pass it on, or None to consume it."""
        q = self.q
        if event_type == q.kCGEventFlagsChanged:
            if self.tracker.held and not self._modifiers_held(event):
                self.tracker.up()  # hold mode: letting go of a modifier ends it
            return event
        is_ours = (
            event_type in (q.kCGEventKeyDown, q.kCGEventKeyUp)
            and q.CGEventGetIntegerValueField(event, q.kCGKeyboardEventKeycode) == self.keycode
        )
        if is_ours and event_type == q.kCGEventKeyUp and self._swallowing:
            self._swallowing = False
            self.tracker.up()
            return None
        if is_ours and event_type == q.kCGEventKeyDown and self._modifiers_held(event):
            self._swallowing = True
            self.tracker.down()
            return None
        return event

    def listener_kwargs(self) -> dict[str, Any]:
        return {"darwin_intercept": self.intercept}


class WindowsInterceptor:
    consumes = True

    def __init__(
        self,
        shortcut: Shortcut,
        tracker: ChordTracker,
        key_state: Callable[[int], int] | None = None,
        suppress: Callable[[], None] | None = None,
    ):
        self.shortcut, self.tracker = shortcut, tracker
        self.vk = windows_vk(shortcut.key)
        self._key_state = key_state or _windows_key_state()
        self._suppress = suppress  # set by HotkeyListener to the pynput listener's suppress_event
        self._modifier_vks = {vk for m in shortcut.modifiers for vk in WIN_MODIFIER_SIDES[m]}
        self._swallowing = False

    def _modifiers_held(self) -> bool:
        return all(self._key_state(WIN_MODIFIER_VK[m]) & KEY_HELD for m in self.shortcut.modifiers)

    def _consume(self) -> None:
        if self._suppress:
            self._suppress()  # pynput raises here to drop the event

    def filter(self, msg: int, data: Any) -> bool:
        is_down, is_up = msg in (WM_KEYDOWN, WM_SYSKEYDOWN), msg in (WM_KEYUP, WM_SYSKEYUP)
        if is_up and data.vkCode in self._modifier_vks and self.tracker.held:
            self.tracker.up()  # hold mode: letting go of a modifier ends it
            return True
        if data.vkCode != self.vk:
            return True
        if is_up and self._swallowing:
            self._swallowing = False
            self.tracker.up()
            self._consume()
        elif is_down and self._modifiers_held():
            self._swallowing = True
            self.tracker.down()
            self._consume()
        return True

    def listener_kwargs(self) -> dict[str, Any]:
        return {"win32_event_filter": self.filter}


class GenericDetector:
    """Detects the shortcut from key names (X11). Cannot consume it."""

    consumes = False

    def __init__(self, shortcut: Shortcut, tracker: ChordTracker):
        self.shortcut, self.tracker = shortcut, tracker
        self.pressed: set[str] = set()

    def press(self, name: str) -> None:
        self.pressed.add(name)
        if name == self.shortcut.key and self.shortcut.modifiers <= self.pressed:
            self.tracker.down()

    def release(self, name: str) -> None:
        self.pressed.discard(name)
        if name == self.shortcut.key or name in self.shortcut.modifiers:
            self.tracker.up()

    def listener_kwargs(self) -> dict[str, Any]:
        return {"on_press": self._on_pynput_press, "on_release": self._on_pynput_release}

    def _on_pynput_press(self, key: Any) -> None:  # pragma: no cover - needs a display
        if name := _pynput_name(key):
            self.press(name)

    def _on_pynput_release(self, key: Any) -> None:  # pragma: no cover - needs a display
        if name := _pynput_name(key):
            self.release(name)


Interceptor = DarwinInterceptor | WindowsInterceptor | GenericDetector


def _import_quartz() -> ModuleType:  # pragma: no cover - macOS only
    import Quartz

    module: ModuleType = Quartz
    return module


def _windows_key_state() -> Callable[[int], int]:  # pragma: no cover - Windows only
    import ctypes

    return ctypes.windll.user32.GetAsyncKeyState  # type: ignore[attr-defined, no-any-return]  # Windows only


def _pynput_name(key: Any) -> str | None:  # pragma: no cover - needs a display
    from pynput.keyboard import Key, KeyCode

    if isinstance(key, Key):
        for m in MODIFIERS:
            if key.name == m or key.name.startswith(m + "_"):
                return m
        return {"enter": "return", "esc": "escape"}.get(key.name, key.name)
    if isinstance(key, KeyCode) and key.char:
        return str(key.char).lower()
    return None


# ------------------------------------------------------------------ permission to see the shortcut
class Permission(Protocol):
    """The OS's permission to see the shortcut (macOS: Accessibility), given to one program."""

    program: str  # the program to allow, as System Settings shows it

    def allowed(self, *, ask: bool = False) -> bool: ...


class Restartable(Protocol):
    def start(self) -> None: ...
    def stop(self) -> None: ...


def needs_permission(program: str) -> str:
    return (
        "The shortcut needs your permission: in System Settings > Privacy & Security > Accessibility, "
        f"switch on {program}. It works as soon as you do."
    )


class ShortcutWatch:
    """Keeps the shortcut working. Until the OS allows it, says so (asking the OS to prompt you, once); once allowed,
    listens afresh, since a keyboard tap made before then sees nothing."""

    def __init__(self, listener: Restartable, permission: Permission, report: Callable[[str], None]):
        self.listener, self.permission, self.report = listener, permission, report
        self._asked = self._blocked = False

    def check(self) -> bool:
        """True once the shortcut is allowed."""
        allowed = self.permission.allowed(ask=not self._asked)
        self._asked = True
        if not allowed:
            if not self._blocked:
                log.warning(needs_permission(self.permission.program))
            self._blocked = True
            self.report(needs_permission(self.permission.program))
        elif self._blocked:
            self._blocked = False
            self.listener.stop()
            self.listener.start()
            self.report("")
        return allowed

    def keep_checking(self, every_s: float = 2.0) -> None:
        """Check until allowed, in the background."""

        def run() -> None:
            while not self.check():
                threading.Event().wait(every_s)

        threading.Thread(target=run, name="mymind-shortcut-permission", daemon=True).start()


class MacAccessibility:  # pragma: no cover - macOS only; see the hardware checklist
    """macOS Accessibility, for the Python running MyMind (the file itself: System Settings lists files, not links)."""

    SETTINGS = "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"

    def __init__(self) -> None:
        self.program = os.path.realpath(sys.executable)

    def allowed(self, *, ask: bool = False) -> bool:
        import HIServices  # pyobjc, installed with pynput on macOS

        options = {HIServices.kAXTrustedCheckOptionPrompt: ask}
        return bool(HIServices.AXIsProcessTrustedWithOptions(options))

    def open_settings(self) -> None:
        subprocess.run(["open", self.SETTINGS], check=False)  # noqa: S603, S607 - macOS's own `open`


def permission_here() -> MacAccessibility | None:  # pragma: no cover - depends on the OS
    """The permission this OS needs for the shortcut, if any (Windows and Linux need none)."""
    return MacAccessibility() if platform.system() == "Darwin" else None


class HotkeyListener:  # pragma: no cover - wiring to the real OS hook; see the hardware checklist
    def __init__(self, shortcut: Shortcut, on_down: Callable[[], None], on_up: Callable[[], None]):
        self.shortcut = shortcut
        self.tracker = ChordTracker(on_down, on_up)
        self._listener: Any = None

    @property
    def paused(self) -> bool:
        return self.tracker.paused

    @paused.setter
    def paused(self, value: bool) -> None:
        self.tracker.paused = value

    def _interceptor(self) -> Interceptor:
        system = platform.system()
        if system == "Darwin":
            return DarwinInterceptor(self.shortcut, self.tracker)
        if system == "Windows":
            return WindowsInterceptor(self.shortcut, self.tracker)
        return GenericDetector(self.shortcut, self.tracker)

    def start(self) -> None:
        from pynput import keyboard

        interceptor = self._interceptor()
        self._listener = keyboard.Listener(**interceptor.listener_kwargs())
        if isinstance(interceptor, WindowsInterceptor):
            interceptor._suppress = self._listener.suppress_event
        self._listener.daemon = True
        self._listener.start()
        note = "" if interceptor.consumes else " (not consumed on this platform)"
        log.info("push-to-talk shortcut: %s%s", self.shortcut, note)

    def stop(self) -> None:
        if self._listener:
            self._listener.stop()
            self._listener = None
