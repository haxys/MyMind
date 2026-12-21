"""Shortcut logic per platform, with the OS APIs faked (the real hooks are covered by the hardware checklist)."""

from types import SimpleNamespace

import pytest

from mymind.client.hotkey import (
    MAC_KEYCODES,
    ChordTracker,
    DarwinInterceptor,
    GenericDetector,
    Shortcut,
    ShortcutWatch,
    WindowsInterceptor,
)

CMD_SHIFT_SPACE = Shortcut.parse("cmd+shift+space")
CTRL_SHIFT_SPACE = Shortcut.parse("ctrl+shift+space")


class Recorder:
    def __init__(self):
        self.events: list[str] = []
        self.tracker = ChordTracker(
            lambda: self.events.append("down"), lambda: self.events.append("up"), dispatch=lambda fn: fn()
        )


# ---------------------------------------------------------------- parsing
@pytest.mark.parametrize(
    ("text", "mods", "key"),
    [
        ("cmd+shift+space", {"cmd", "shift"}, "space"),
        ("Ctrl + Shift + Space", {"ctrl", "shift"}, "space"),
        ("option+command+k", {"alt", "cmd"}, "k"),
        ("f13", set(), "f13"),
    ],
)
def test_shortcut_parsing(text, mods, key):
    s = Shortcut.parse(text)
    assert s.modifiers == frozenset(mods)
    assert s.key == key


@pytest.mark.parametrize("bad", ["", "ctrl+shift", "a+b", "ctrl+banana"])
def test_bad_shortcuts_are_rejected(bad):
    with pytest.raises(ValueError, match=r"shortcut|key"):
        Shortcut.parse(bad)


# ---------------------------------------------------------------- chord tracker
def test_tracker_ignores_key_repeat_and_pauses():
    r = Recorder()
    r.tracker.down()
    r.tracker.down()  # auto-repeat while held
    r.tracker.up()
    r.tracker.up()
    assert r.events == ["down", "up"]
    r.tracker.paused = True
    r.tracker.down()
    r.tracker.up()
    assert r.events == ["down", "up"]


# ---------------------------------------------------------------- macOS
FakeQuartz = SimpleNamespace(
    kCGEventKeyDown=10,
    kCGEventKeyUp=11,
    kCGEventFlagsChanged=12,
    kCGKeyboardEventKeycode=9,
    kCGEventFlagMaskCommand=1 << 20,
    kCGEventFlagMaskShift=1 << 17,
    kCGEventFlagMaskControl=1 << 18,
    kCGEventFlagMaskAlternate=1 << 19,
    CGEventGetIntegerValueField=lambda event, _field: event.keycode,
    CGEventGetFlags=lambda event: event.flags,
)
CMD_SHIFT = FakeQuartz.kCGEventFlagMaskCommand | FakeQuartz.kCGEventFlagMaskShift


def mac_event(key: str, flags: int = 0):
    return SimpleNamespace(keycode=MAC_KEYCODES[key], flags=flags)


def test_mac_consumes_the_shortcut_and_reports_press_and_release():
    r = Recorder()
    mac = DarwinInterceptor(CMD_SHIFT_SPACE, r.tracker, quartz=FakeQuartz)
    assert mac.intercept(FakeQuartz.kCGEventKeyDown, mac_event("space", CMD_SHIFT)) is None
    assert mac.intercept(FakeQuartz.kCGEventKeyDown, mac_event("space", CMD_SHIFT)) is None  # repeat
    assert mac.intercept(FakeQuartz.kCGEventKeyUp, mac_event("space", 0)) is None  # modifiers already let go
    assert r.events == ["down", "up"]


def test_mac_lets_everything_else_through():
    r = Recorder()
    mac = DarwinInterceptor(CMD_SHIFT_SPACE, r.tracker, quartz=FakeQuartz)
    plain_space = mac_event("space", 0)
    cmd_space = mac_event("space", FakeQuartz.kCGEventFlagMaskCommand)  # Spotlight must keep working
    other = mac_event("k", CMD_SHIFT)
    for ev in (plain_space, cmd_space, other):
        assert mac.intercept(FakeQuartz.kCGEventKeyDown, ev) is ev
        assert mac.intercept(FakeQuartz.kCGEventKeyUp, ev) is ev
    assert r.events == []


def test_mac_hold_mode_ends_when_a_modifier_is_released():
    r = Recorder()
    mac = DarwinInterceptor(CMD_SHIFT_SPACE, r.tracker, quartz=FakeQuartz)
    mac.intercept(FakeQuartz.kCGEventKeyDown, mac_event("space", CMD_SHIFT))
    flags_event = SimpleNamespace(keycode=56, flags=FakeQuartz.kCGEventFlagMaskCommand)  # shift released
    assert mac.intercept(FakeQuartz.kCGEventFlagsChanged, flags_event) is flags_event
    assert r.events == ["down", "up"]


# ---------------------------------------------------------------- Windows
class SuppressedError(Exception):
    pass


def win(r, held: set[str]):
    vk = {"ctrl": 0x11, "shift": 0x10, "alt": 0x12, "cmd": 0x5B}

    def key_state(code):
        return 0x8000 if any(vk[m] == code for m in held) else 0

    def suppress():
        raise SuppressedError

    return WindowsInterceptor(CTRL_SHIFT_SPACE, r.tracker, key_state=key_state, suppress=suppress)


WM_KEYDOWN, WM_KEYUP = 0x100, 0x101
SPACE = SimpleNamespace(vkCode=0x20)


def test_windows_consumes_the_shortcut():
    r = Recorder()
    w = win(r, {"ctrl", "shift"})
    with pytest.raises(SuppressedError):
        w.filter(WM_KEYDOWN, SPACE)
    with pytest.raises(SuppressedError):
        w.filter(WM_KEYUP, SPACE)
    assert r.events == ["down", "up"]


def test_windows_lets_plain_space_and_other_keys_through():
    r = Recorder()
    assert win(r, set()).filter(WM_KEYDOWN, SPACE) is True
    assert win(r, {"ctrl"}).filter(WM_KEYDOWN, SPACE) is True  # Ctrl+Space belongs to other apps
    assert win(r, {"ctrl", "shift"}).filter(WM_KEYDOWN, SimpleNamespace(vkCode=0x41)) is True
    assert r.events == []


# ---------------------------------------------------------------- Linux (detect only, not consumed)
def test_generic_detector_tracks_the_chord_by_key_names():
    r = Recorder()
    g = GenericDetector(CTRL_SHIFT_SPACE, r.tracker)
    g.press("space")  # no modifiers yet
    g.press("ctrl")
    g.press("shift")
    g.press("space")
    g.press("space")  # repeat
    g.release("shift")  # hold mode: letting go of a modifier ends it
    g.release("space")
    assert r.events == ["down", "up"]


# ------------------------------------------------------------------ permission to see the shortcut
class Permission:
    """The OS's permission (macOS Accessibility), which you give in System Settings while MyMind runs."""

    program = "/opt/py/bin/python3.13"

    def __init__(self, allowed=False):
        self.given = allowed
        self.asked = 0  # times the OS was asked to prompt you

    def allowed(self, *, ask=False):
        self.asked += ask and not self.given
        return self.given


class Listener:
    """A keyboard tap sees the shortcut only if it was made while allowed."""

    def __init__(self, permission):
        self.permission, self.works = permission, False

    def start(self):
        self.works = self.permission.given

    def stop(self):
        self.works = False


def watch(permission):
    listener, said = Listener(permission), []
    listener.start()
    return ShortcutWatch(listener, permission, said.append), listener, said


def test_a_shortcut_not_allowed_says_which_program_to_allow_and_asks_only_once():
    permission = Permission()
    w, listener, said = watch(permission)
    assert not w.check()
    assert not w.check()
    assert not listener.works
    assert permission.program in said[-1]
    assert "Accessibility" in said[-1]
    assert permission.asked == 1


def test_the_shortcut_works_as_soon_as_it_is_allowed_with_no_restart():
    permission = Permission()
    w, listener, said = watch(permission)
    w.check()
    permission.given = True
    assert w.check()
    assert listener.works
    assert said[-1] == ""  # the problem is gone


def test_an_allowed_shortcut_says_nothing():
    w, listener, said = watch(Permission(allowed=True))
    assert w.check()
    assert listener.works
    assert said == []
