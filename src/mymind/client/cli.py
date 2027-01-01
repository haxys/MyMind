"""`mymind-client`: runs on every device (including the server machine itself)."""

from __future__ import annotations

import argparse
import contextlib
import logging
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .config import ClientConfig, config_dir
from .connection import Server
from .here import tray_job

if TYPE_CHECKING:
    import numpy as np

    from ..autostart import Autostart
    from ..local import ThisComputer
    from .app import ClientApp
    from .hotkey import HotkeyListener, Permission
    from .launcher import Launcher
    from .tray import Tray


def paired_server(cfg: ClientConfig, *, quiet: bool = False) -> Server | None:
    """The paired server, or None (said why, unless `quiet`)."""
    token = cfg.load_token() if cfg.server else None
    if not cfg.server or not token or not cfg.cert_path.exists():
        if not quiet:
            print(
                "not paired yet: `mymind-client run` pairs in your browser (or `mymind-client pair`)", file=sys.stderr
            )
        return None
    return Server(cfg.server, token, cfg.cert_path.read_text(encoding="utf-8"))


def _pair_here(name: str | None) -> int:
    from ..local import pair_on_this_machine

    cfg = ClientConfig.load()
    if name:
        cfg.device = name
    here = pair_on_this_machine(cfg, wait_s=0)
    if here is None:
        print("no MyMind server is running on this computer: give its name and a code", file=sys.stderr)
        return 1
    print(f"Paired with the server on this computer ({here.server}) as {here.device!r}")
    return 0


def cmd_pair(args: argparse.Namespace) -> int:
    from .pairing import Pairing, PairingError

    if not args.server:
        return _pair_here(args.name)
    if not args.code:
        print("a pairing code is needed: run `mymind pair` on the server", file=sys.stderr)
        return 1
    pairing = Pairing(ClientConfig.load())
    try:
        fp = pairing.reach(args.server)
        print(f"Server certificate fingerprint: {fp}")
        if args.fingerprint and args.fingerprint.replace(" ", "").upper() != fp.replace(" ", ""):
            print("fingerprint does NOT match; not pairing", file=sys.stderr)
            return 1
        if not (args.yes or args.fingerprint):
            ans = input("Does this match the fingerprint shown with the code on the server? [y/N] ")
            if ans.strip().lower() not in ("y", "yes"):
                print("not paired")
                return 1
        paired = pairing.finish(args.code, args.name)
    except PairingError as e:
        print(e, file=sys.stderr)
        return 1
    print(f"Paired with {paired.server} as {paired.device!r}. Settings in {pairing.cfg.dir}")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    server = paired_server(ClientConfig.load())
    if not server:
        return 1
    print(server.status())
    return 0


def _reached(server: Server, call: Callable[[], dict[str, Any]]) -> dict[str, Any] | None:
    """What `server` answered, or None (said why) if it couldn't be reached or refused."""
    import httpx

    from .connection import ServerError

    try:
        return call()
    except httpx.HTTPError as e:
        print(f"can't reach the server at {server.url}: is it running? ({e})", file=sys.stderr)
    except ServerError as e:
        print(f"the server said no: {e}", file=sys.stderr)
    return None


def say_to(server: Server, text: str) -> int:
    """Say `text` to `server`, as if spoken, and show the reply."""
    from .show import match_lines

    reply = _reached(server, lambda: server.say(text))
    if reply is None:
        return 1
    print("\n".join([str(reply["reply"]), *match_lines(reply.get("matches") or [])]))
    return 0


def ask_of(server: Server, question: str) -> int:
    """Ask `server` a question (nothing is saved) and show the answer, the cards found and how it was answered."""
    from .show import match_lines

    reply = _reached(server, lambda: server.ask(question))
    if reply is None:
        return 1
    print("\n".join([str(reply["reply"]), *match_lines(reply.get("matches") or [])]))
    if reply.get("how"):
        print(f"answered by {reply['how']}")
    return 0 if reply.get("matches") else 1


def cmd_say(args: argparse.Namespace) -> int:
    server = paired_server(ClientConfig.load())
    if not server:
        return 1
    return say_to(server, " ".join(args.text))


def cmd_send(args: argparse.Namespace) -> int:
    """Send a WAV file as if it were spoken: tests the voice round-trip without a mic or shortcut."""
    from ..speech.audio import SAMPLE_RATE, decode_audio, float_to_pcm16, resample, write_wav
    from .show import match_lines

    server = paired_server(ClientConfig.load())
    if not server:
        return 1
    audio, sr = decode_audio(Path(args.file).read_bytes())
    pcm = float_to_pcm16(resample(audio, sr, SAMPLE_RATE))
    t0 = time.perf_counter()
    s = server.capture()
    s.start()
    for i in range(0, len(pcm), 3200):  # 100 ms chunks, like the live recorder
        s.send_audio(pcm[i : i + 3200])
    t_end = time.perf_counter()
    reply_audio: list[tuple[np.ndarray, int]] = []
    for ev in s.finish():
        if ev.type == "transcript":
            print(f"transcript: {ev.text}")
        elif ev.type == "reply":
            print("\n".join([f"reply:      {ev.text}", *match_lines(ev.data.get("matches") or [])]))
        elif ev.type == "audio":
            if not reply_audio:
                print(f"first reply audio after {(time.perf_counter() - t_end) * 1000:.0f} ms")
            reply_audio.append((ev.audio, ev.sample_rate))
        elif ev.type == "error":
            print(f"error: {ev.text}", file=sys.stderr)
            return 1
        elif ev.type == "done":
            print(f"timings:    {ev.data.get('timings')}")
            if ev.data.get("audio_saved"):
                print(f"saved:      {ev.data['audio_saved']}")
    if args.save_reply and reply_audio:
        import numpy as np

        sr = reply_audio[0][1]
        joined = np.concatenate([resample(a, r, sr) for a, r in reply_audio])
        write_wav(args.save_reply, float_to_pcm16(joined), sr)
        print(f"reply audio written to {args.save_reply}")
    print(f"total {(time.perf_counter() - t0) * 1000:.0f} ms")
    return 0


def _client_app(cfg: ClientConfig) -> tuple[ClientApp, ThisComputer]:
    from ..discovery import find
    from ..local import ThisComputer
    from .app import ClientApp

    paired = paired_server(cfg, quiet=True)
    here = ThisComputer(cfg)
    token, cert = (paired.token, paired.cert_pem) if paired else ("", "")
    return ClientApp(cfg, token, cert, pair_here=here.pair, find_server=find), here


def _start_shortcut(hotkeys: HotkeyListener, permission: Permission | None, app: ClientApp) -> None:
    """Listen for the shortcut; where the OS must allow that (macOS), say so until it does, then listen afresh."""
    from .hotkey import ShortcutWatch

    try:
        hotkeys.start()
    except Exception as e:  # noqa: BLE001 - e.g. Wayland; the app still works via the menu
        logging.error("could not register %s: %s. Use `mymind-client toggle` or the menu.", hotkeys.shortcut, e)
    if permission is not None:
        watch = ShortcutWatch(hotkeys, permission, app.report_shortcut)
        if not watch.check():
            watch.keep_checking()


def cmd_run(args: argparse.Namespace) -> int:
    from .control import tray_running

    cfg = ClientConfig.load()
    if tray_running(cfg):  # from the launcher, say, while it's already running: one tray, one shortcut
        print("MyMind is already running: its icon is in the menu bar (or the tray).")
        return 0
    from .control import ControlServer
    from .hotkey import HotkeyListener, Shortcut, permission_here

    if args.log:
        from ..autostart import log_to

        log_to(Path(args.log))
    if args.mode:
        cfg.mode = args.mode
    from .pairing_page import PairingPage

    app, here = _client_app(cfg)
    shortcut = Shortcut.parse(cfg.shortcut)
    hotkeys = HotkeyListener(shortcut, app.shortcut_down, app.shortcut_up)
    stopping = threading.Event()
    tray: Tray | None = None

    def quit_asked() -> None:  # `mymind-client quit`, or an update
        if tray is not None:
            tray.quit()
        else:
            stopping.set()

    control = ControlServer(app, quit=quit_asked)

    permission = permission_here()

    def setup() -> None:
        _start_shortcut(hotkeys, permission, app)  # (before the control socket opens, so setup asking hears)
        control.start()
        app.watch()
        if not app.paired:  # the first start: say how to pair, without making you wait
            PairingPage(cfg, lambda p: app.use_server(p.server, p.token, p.cert_pem), here=here).show()

    def quit_() -> None:
        app.stop_watching()
        hotkeys.stop()
        control.stop()

    if args.no_tray:
        setup()
        app.subscribe(lambda a: print(f"[{a.state.value}] {a.last_reply if a.state.value == 'speaking' else ''}"))
        print(f"push-to-talk: {shortcut} ({cfg.mode} mode). Ctrl-C to quit.")
        with contextlib.suppress(KeyboardInterrupt):
            while not stopping.wait(1):  # (a wait with no timeout wouldn't see Ctrl-C on Windows)
                pass
        quit_()
        return 0

    from .tray import Tray

    def mode_changed(_mode: str) -> None:
        cfg.save()

    tray = Tray(app, quit_, mode_changed, open_settings=permission.open_settings if permission else None)
    tray.run(setup)
    return 0


def cmd_service(args: argparse.Namespace, autostart: Autostart | None = None) -> int:
    from .. import autostart as auto

    code = auto.manage(args.action, tray_job(), autostart or auto.for_this_system(gui=True), "The MyMind client")
    if args.action == "install" and not paired_server(ClientConfig.load(), quiet=True):
        print("It isn't paired yet: it opens a pairing page in your browser when it starts.")
    return code


def cmd_launcher(args: argparse.Namespace, launcher: Launcher | None = None) -> int:
    from ..autostart import AutostartError
    from .launcher import for_this_system

    launcher = launcher or for_this_system()
    if args.action == "uninstall":
        print(f"Removed {launcher.uninstall()}")
        return 0
    try:
        print(f"MyMind is with your other apps: {launcher.install(tray_job())}")
    except AutostartError as e:
        print(f"no launcher made: {e}", file=sys.stderr)
        return 1
    return 0


def cmd_discover(args: argparse.Namespace) -> int:
    from ..discovery import look

    servers = look(args.seconds)
    if not servers:
        print("no MyMind server answered on this network")
        return 1
    for s in servers:
        print(f"{s.name}  {s.address}  fingerprint {s.fingerprint}  (version {s.version})")
    return 0


def cmd_devices(_args: argparse.Namespace) -> int:
    from .audio_io import list_inputs

    cfg = ClientConfig.load()
    for index, name, default in list_inputs():
        print(f"{'*' if default else ' '} {index:>3}  {name}")
    print('\n* = system default. To use another, set input_device = "<number or part of the name>"')
    print(f"in {config_dir() / 'client.toml'} (now: {cfg.input_device or 'system default'}).")
    return 0


def cmd_mic_test(args: argparse.Namespace) -> int:
    import platform

    from .audio_io import Recorder
    from .micdiag import diagnose

    cfg = ClientConfig.load()
    levels: list[float] = []
    mic = Recorder(lambda _pcm, level: levels.append(level), args.device or cfg.input_device)
    print(
        f"Recording {args.seconds:g} s from {args.device or cfg.input_device or 'the system default mic'}: speak now…"
    )
    mic.start()
    time.sleep(args.seconds)
    mic.stop()
    peak = max(levels, default=0.0)
    print(f"loudest level: {peak:.4f}  ({len(levels)} chunks received)")
    problem = diagnose(peak, platform.system())
    print(problem or "Sounds fine: MyMind can hear you.")
    return 1 if problem else 0


def cmd_record_sentences(args: argparse.Namespace) -> int:
    from .audio_io import Recorder
    from .reading import record_sentences

    source = Path(args.sentences).expanduser()
    try:
        sentences = source.read_text(encoding="utf-8").splitlines()
    except OSError as e:
        print(f"can't read {source}: {e.strerror}", file=sys.stderr)
        return 1
    mic = Recorder(lambda _pcm, _level: None, args.device or ClientConfig.load().input_device)
    made = record_sentences(sentences, source.parent, args.microphone, mic)
    print(f"\n{made} recorded, in {source.parent}")
    return 0


def cmd_toggle(args: argparse.Namespace) -> int:
    from .control import send_control

    try:
        print(send_control(ClientConfig.load(), args.cmd))
    except (FileNotFoundError, ConnectionError, OSError):
        print("the MyMind client isn't running", file=sys.stderr)
        return 1
    return 0


def _microphone_commands(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p = sub.add_parser("devices", help="list microphones")
    p.set_defaults(fn=cmd_devices)

    p = sub.add_parser("mic-test", help="record a few seconds and say whether MyMind can hear you")
    p.add_argument("--seconds", type=float, default=3.0)
    p.add_argument("--device", help="number or part of the name (default: input_device setting, else system default)")
    p.set_defaults(fn=cmd_mic_test)

    p = sub.add_parser(
        "record-sentences", help="read sentences aloud, to compare speech engines (mymind bench-hearing)"
    )
    p.add_argument("sentences", help="the sentences.txt that bench-hearing wrote; recordings go beside it")
    p.add_argument("--microphone", required=True, help="what to call this microphone in the results, such as desk")
    p.add_argument("--device", help="number or part of the name (default: input_device setting, else system default)")
    p.set_defaults(fn=cmd_record_sentences)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one INFO line per request is noise
    ap = argparse.ArgumentParser(prog="mymind-client", description=f"MyMind client (settings in {config_dir()})")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("pair", help="pair this device with the server")
    p.add_argument(
        "server",
        nargs="?",
        help="the server's name or address, e.g. my-server.local (none: the server on this computer)",
    )
    p.add_argument("code", nargs="?", help="code shown by `mymind pair` on the server")
    p.add_argument("--name", help="device name (default: this computer's name)")
    p.add_argument("--fingerprint", help="expected server fingerprint (skips the prompt if it matches)")
    p.add_argument("--yes", action="store_true", help="don't ask to confirm the fingerprint")
    p.set_defaults(fn=cmd_pair)

    p = sub.add_parser("run", help="start the menu-bar app and push-to-talk shortcut")
    p.add_argument("--mode", choices=["tap", "hold"])
    p.add_argument("--no-tray", action="store_true", help="no menu-bar icon (terminal only)")
    p.add_argument("--log", help="write output to this file instead of the terminal")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("service", help="start the client when you log in (or stop doing so)")
    p.add_argument("action", choices=["install", "uninstall", "status"])
    p.set_defaults(fn=cmd_service)

    p = sub.add_parser("launcher", help="add MyMind to your apps, with its icon (or take it away)")
    p.add_argument("action", choices=["install", "uninstall"])
    p.set_defaults(fn=cmd_launcher)

    p = sub.add_parser("say", help='type instead of speaking: mymind-client say "remember that …"')
    p.add_argument("text", nargs="+")
    p.set_defaults(fn=cmd_say)

    p = sub.add_parser("send", help="send a WAV file as a capture (tests the round-trip without a mic)")
    p.add_argument("file")
    p.add_argument("--save-reply", metavar="WAV")
    p.set_defaults(fn=cmd_send)

    _microphone_commands(sub)

    p = sub.add_parser("discover", help="list the MyMind servers on this network")
    p.add_argument("--seconds", type=float, default=3.0)
    p.set_defaults(fn=cmd_discover)

    p = sub.add_parser("status", help="check the connection to the server")
    p.set_defaults(fn=cmd_status)

    from .control import COMMANDS

    for name, help_ in COMMANDS.items():
        p = sub.add_parser(name, help=help_ + " (for desktop shortcuts, Shortcuts.app, Stream Deck…)")
        p.set_defaults(fn=cmd_toggle, cmd=name)

    args = ap.parse_args(argv)
    try:
        code: int = args.fn(args)
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        return 130  # what shells expect after Ctrl-C
    return code


if __name__ == "__main__":
    sys.exit(main())
