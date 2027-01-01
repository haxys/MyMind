"""`mymind`: the command line. Most commands run on the server; `ask` and `say` work on any paired computer too."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from contextlib import closing
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .config import DEFAULT_STATE, Config

if TYPE_CHECKING:
    from .autostart import Autostart
    from .core.embedding import Embedder
    from .core.service import MemoryService
    from .setup import Parts
    from .uninstall import Parts as UninstallParts
    from .update import Installed


def _cfg(args: argparse.Namespace) -> Config:
    cfg = Config.load(args.state)
    if getattr(args, "vault", None):
        cfg.vault = Path(args.vault).expanduser()
    return cfg


def _mymind(cfg: Config, history: bool | None = None, *, embed: bool = False) -> MemoryService:
    from .core.service import MemoryService
    from .nlu.embed import make_embedder
    from .nlu.phrasebook import phrases_for

    return MemoryService(
        cfg.vault,
        cfg.state_dir,
        history=cfg.history.enabled if history is None else history,
        summarize=phrases_for("en").summary_of,
        watch_quiet_s=cfg.watch.quiet_s,
        commit_quiet_s=cfg.history.commit_quiet_s,
        embedder=make_embedder(cfg.embedding) if embed else None,
    )


def _embed_all(eng: MemoryService) -> str:
    """Embed what needs it; describe how search will work."""
    if eng.embedder is None:
        return "search: keywords only"
    eng.embed_missing()
    waiting = eng.index.unembedded_count()
    if waiting:
        return f"search: keywords only for {waiting} card(s): {eng.embedder.name} not reachable (is it pulled?)"
    return f"search: keywords + meaning ({eng.embedder.name})"


def cmd_setup(args: argparse.Namespace, parts: Parts | None = None) -> int:
    from .setup import Defaults, Parts, Setup

    parts = parts or Parts()
    if args.yes:
        parts.console = Defaults()
    vault = Path(args.vault).expanduser() if args.vault else None
    return Setup(parts).run(Path(args.state).expanduser(), vault)


def cmd_init(args: argparse.Namespace) -> int:
    from .certs import fingerprint
    from .local import init_server

    done = init_server(_cfg(args))
    cfg = _cfg(args)
    print(f"config:  {done.config}")
    print(f"vault:   {done.vault}  (version history {'on' if cfg.history.enabled else 'off'})")
    print(f"index:   {done.index}")
    print(f"server certificate fingerprint: {fingerprint(done.cert.read_text())}")
    print("\nNext: `mymind serve`, then `mymind pair` to connect a client.")
    return 0


def cmd_reindex(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    with closing(_mymind(_cfg(args), history=False, embed=True)) as eng:
        stats = eng.rebuild() if args.full else eng.scan()
        search = _embed_all(eng)
    print(f"{stats} in {time.perf_counter() - t0:.2f}s\n{search}")
    return 0


NO_SERVER_HERE = "no MyMind server is set up on this computer: leave out --local to ask the server you're paired with"


def _asks_here(args: argparse.Namespace) -> bool:
    """Whether `mymind ask` reads a vault on this computer (a server's, or one named) rather than asking the paired
    server: on the server's own computer, or with an option only a vault here can use."""
    from .local import server_here

    if args.remote:
        return False
    return bool(args.local or args.keywords_only or args.no_model or args.vault) or server_here(args.state)


def cmd_ask(args: argparse.Namespace) -> int:
    from .client.cli import ask_of, paired_server
    from .client.config import ClientConfig
    from .local import server_here

    question = " ".join(args.question)
    if not _asks_here(args):
        server = paired_server(ClientConfig.load())
        return ask_of(server, question) if server else 1
    if not (args.vault or server_here(args.state)):
        print(NO_SERVER_HERE, file=sys.stderr)
        return 1
    return _ask_here(args, question)


def _ask_here(args: argparse.Namespace, question: str) -> int:
    """Answer from the vault on this computer, and show how: which search found each card, and what answered."""
    from dataclasses import asdict

    from .assistant import Assistant
    from .client.show import match_lines
    from .nlu.llm import make_llm
    from .nlu.parser import Parser

    cfg = _cfg(args)
    if args.keywords_only:
        cfg.embedding.backend = "none"
    eng = _mymind(cfg, history=False, embed=True)
    try:
        eng.scan()
        search = _embed_all(eng)
        llm = None if args.no_model else make_llm(cfg.llm)
        assistant = Assistant(
            eng, Parser(llm), cfg.embedding.min_similarity, answer_temperature=cfg.llm.answer_temperature
        )
        reply = assistant.answer(question, datetime.now().astimezone())
    finally:
        eng.close()
    print("\n".join([reply.text, *match_lines([asdict(m) for m in reply.matches])]))
    print(f"{search}; model {llm.name if llm else 'none'}")
    if reply.how:
        print(f"answered by {reply.how}")
    return 0 if reply.matches else 1


def cmd_say(args: argparse.Namespace) -> int:
    """Say something to the server, as if spoken. On the server's own computer, push-to-talk here is paired with it
    first if it isn't yet, so the one conversation (and its yes-or-no questions, interview and undo) stays there."""
    from .client.cli import paired_server, say_to
    from .client.config import ClientConfig
    from .local import pair_on_this_machine, server_here

    cfg = ClientConfig.load()
    server = paired_server(cfg, quiet=True)
    if server is None and server_here(args.state):
        if pair_on_this_machine(cfg, args.state, wait_s=0) is None:
            print("the server on this computer isn't running: start it with `mymind serve`", file=sys.stderr)
            return 1
        server = paired_server(ClientConfig.load(), quiet=True)
    if server is None:
        paired_server(cfg)  # says how to pair
        return 1
    return say_to(server, " ".join(args.text))


def cmd_find(args: argparse.Namespace) -> int:
    from .core.index import SearchFilters

    filters = SearchFilters(
        type=args.type,
        people=tuple(args.person or ()),
        places=tuple(args.place or ()),
        since=args.since,
        until=args.until,
    )
    with closing(_mymind(_cfg(args), history=False)) as eng:
        eng.scan()
        hits = eng.find(" ".join(args.query), filters, limit=args.n)
    if not hits:
        print("nothing found")
        return 1
    for h in hits:
        n = h.note
        print(f"{n.occurred or '          '}  {n.title}  ({n.type})\n            {h.snippet}\n            {n.path}")
    return 0


def cmd_merge_answers(args: argparse.Namespace) -> int:
    from .core.undo import UndoError
    from .merge_answers import UNDO_AS, AnswerMerger
    from .phrasing import change_said
    from .saying import ENGLISH, replies_for

    say = replies_for(ENGLISH)
    eng = _mymind(_cfg(args))
    try:
        eng.scan()
        if args.undo:
            try:
                print(say("undone", what=change_said(eng.undo(UNDO_AS), say)))
            except UndoError as e:
                print(say(e.why))
                return 1
            return 0
        merger = AnswerMerger(eng)
        plan = merger.plan()
        for move in plan.moves:
            print(f"{move.title}\n  -> {move.subject.title}{'' if move.subject.path else ' (a new page)'}")
        for title, why in plan.left:
            print(f"{title}\n  left as it is: {why}")
        if not plan.moves:
            print("No interview answers to merge.")
        elif args.apply:
            merger.apply(plan)
            print(f"Merged {len(plan.moves)}. To take it all back: mymind merge-answers --undo")
        else:
            print(f"{len(plan.moves)} to merge; nothing is changed yet. To do it: mymind merge-answers --apply")
    finally:
        eng.close()
    return 0


def cmd_watch(args: argparse.Namespace) -> int:
    logging.getLogger().setLevel(logging.INFO)
    eng = _mymind(_cfg(args))
    print(eng.scan())
    eng.start_watching()
    print(f"watching {eng.vault.root}; Ctrl-C to stop")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        eng.close()
    return 0


def cmd_history(args: argparse.Namespace) -> int:
    from .core.history import History

    cfg = _cfg(args)
    for c in History(cfg.vault).log(limit=args.n, path=args.path):
        when = datetime.fromtimestamp(c.time).strftime("%Y-%m-%d %H:%M")
        print(f"{c.sha[:8]}  {when}  {c.message}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .certs import fingerprint
    from .server.app import create_app
    from .server.tls import ensure_cert

    if args.log:
        from .autostart import log_to

        log_to(Path(args.log))
    cfg = _cfg(args)
    if args.host:
        cfg.host = args.host
    if args.port:
        cfg.port = args.port
    if not cfg.config_path.exists():
        print(f"no config at {cfg.config_path}; run `mymind init` first", file=sys.stderr)
        return 1
    cert, key = ensure_cert(cfg.state_dir)
    print(f"MyMind server on https://{cfg.host}:{cfg.port}  (vault {cfg.vault})")
    print(f"certificate fingerprint: {fingerprint(cert.read_text())}")
    uvicorn.run(
        create_app(cfg), host=cfg.host, port=cfg.port, ssl_certfile=str(cert), ssl_keyfile=str(key), log_level="info"
    )
    return 0


def cmd_service(args: argparse.Namespace, autostart: Autostart | None = None) -> int:
    from . import autostart as auto
    from .local import server_job

    cfg = _cfg(args)
    if args.action == "install" and not cfg.config_path.exists():
        print(f"no config at {cfg.config_path}; run `mymind init` first", file=sys.stderr)
        return 1
    at_boot = getattr(args, "at_boot", False)
    starts = autostart or auto.for_this_system(at_boot=at_boot)
    when = "when this computer starts" if at_boot else "when you log in"
    return auto.manage(args.action, server_job(cfg.state_dir), starts, "The MyMind server", when)


def cmd_update(args: argparse.Namespace) -> int:
    from .update import FROM_SOURCE, Installed

    installed = Installed.at(Path(sys.prefix))
    if installed is None:
        print(FROM_SOURCE, file=sys.stderr)
        return 1
    return _update_this_copy(installed, args.state, args.source)


def _update_this_copy(installed: Installed, state: Path, source: str | None) -> int:  # pragma: no cover - runs uv
    import platform
    from functools import partial

    from .update import Update, find_uv, finish_in_new_window, restart_with_new_copy, stop_on_windows, stream

    uv = find_uv()
    if uv is None:
        print("uv, which installed MyMind, isn't there any more: run the setup script again.", file=sys.stderr)
        return 1
    windows = platform.system() == "Windows"
    restart = partial(restart_with_new_copy, state)
    hand_off = partial(finish_in_new_window, state=state)
    return Update(uv, installed, stream, restart, windows=windows, stop=stop_on_windows, hand_off=hand_off)(source)


def cmd_restart(args: argparse.Namespace) -> int:  # pragma: no cover - this computer's own starts
    from . import autostart as auto
    from .client.here import PushToTalk
    from .update import restart_here

    return restart_here(args.state, lambda at_boot: auto.for_this_system(at_boot=at_boot), PushToTalk.here())


def cmd_uninstall(args: argparse.Namespace, parts: UninstallParts | None = None) -> int:
    from .uninstall import Uninstall

    parts = parts or _uninstall_parts()  # pragma: no cover - this computer's own
    from .client.config import config_dir

    return Uninstall(parts).run(args.state, config_dir(), confirmed=args.yes)


def _uninstall_parts() -> UninstallParts:  # pragma: no cover - this computer's own
    import platform

    from . import autostart as auto
    from .client.here import PushToTalk
    from .setup import Terminal
    from .uninstall import Parts, forget_pairing, remove_program
    from .update import find_uv, stop_on_windows

    windows = platform.system() == "Windows"
    return Parts(
        console=Terminal(),
        server_starts=lambda at_boot: auto.for_this_system(at_boot=at_boot),
        push_to_talk=PushToTalk.here(),
        remove_program=lambda: remove_program(find_uv(), windows=windows),
        forget_pairing=forget_pairing,
        stop_running=stop_on_windows if windows else lambda: None,
    )


def cmd_backup(args: argparse.Namespace) -> int:
    from .core.backup import Backup, BackupError, system_backup

    cfg = _cfg(args)
    folder = args.to or cfg.backup.dir
    days = cfg.backup.warn_after_days
    backup = Backup(cfg.vault, cfg.state_dir, folder, warn_after_days=days, system=system_backup())
    code = 0
    if not args.status:
        try:
            backup.run()
            print(f"Backed up the vault to {folder}")
        except BackupError as e:
            print(e, file=sys.stderr)
            code = 1
    s = backup.status()
    print(f"Last backup: {s.last:%Y-%m-%d %H:%M} ({s.by})" if s.last else "Last backup: never")
    if s.due:
        print(s.advice)
    return code


def cmd_pair(args: argparse.Namespace) -> int:
    from .certs import fingerprint
    from .server.auth import CODE_TTL_S, Devices
    from .server.tls import ensure_cert

    cfg = _cfg(args)
    cert, _ = ensure_cert(cfg.state_dir)
    code = Devices(cfg.state_dir).new_code()
    print(f"Pairing code: {code[:3]} {code[3:]}   (valid {CODE_TTL_S // 60} minutes, single use)")
    print(f"Server fingerprint: {fingerprint(cert.read_text())}")
    print(f"On the client:  mymind-client pair https://<this-mac>.local:{cfg.port} {code}")
    print("Check that the fingerprint the client shows matches the one above.")
    return 0


def cmd_devices(args: argparse.Namespace) -> int:
    from .server.auth import Devices

    d = Devices(_cfg(args).state_dir)
    if args.revoke:
        ok = d.revoke(args.revoke)
        print("revoked" if ok else "no such device")
        return 0 if ok else 1
    for name, info in d.list().items():
        seen = (
            datetime.fromtimestamp(info["last_seen"]).strftime("%Y-%m-%d %H:%M") if info.get("last_seen") else "never"
        )
        print(f"{name:<24} last seen {seen}")
    return 0


def cmd_seed(args: argparse.Namespace) -> int:
    from .testdata.seed import generate
    from .testdata.year import generate_year

    try:
        counts = (generate_year if args.year else generate)(Path(args.dest).expanduser(), overwrite=args.force)
    except FileExistsError:
        print(f"{args.dest} already exists; add --force to replace it with a fresh test vault", file=sys.stderr)
        return 1
    print(f"test vault written to {args.dest}: {counts}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from .eval import MARGINS, SWEEP, load_queries, run_eval, run_sweep, sweep_table

    vault = Path(args.vault).expanduser() if args.vault else None
    if vault is None:
        print("give --vault (e.g. the folder from `mymind seed-test-vault`)", file=sys.stderr)
        return 2
    from .nlu.embed import make_embedder
    from .recall import MARGIN
    from .testdata.year import load_year_queries

    cfg = _cfg(args)
    embedder = None if args.keywords_only else make_embedder(cfg.embedding)
    queries = load_year_queries() if args.year else load_queries(Path(args.queries) if args.queries else None)
    if args.answers:
        return _eval_answers(cfg, args, vault, queries, embedder)
    if args.sweep or len(args.min_similarity or []) > 1:
        margins = MARGINS if args.sweep else (MARGIN,)
        reports = run_sweep(vault, queries, args.min_similarity or SWEEP, margins=margins, embedder=embedder)
        print(f"search: {reports[0].search}\n{sweep_table(reports)}")
        return 0
    threshold = args.min_similarity[0] if args.min_similarity else cfg.embedding.min_similarity
    report = run_eval(vault, queries, embedder=embedder, min_similarity=threshold)
    print(f"search: {report.search}, min_similarity {threshold:.2f}\n{report.table(verbose=args.verbose)}")
    return 0


def _eval_answers(
    cfg: Config, args: argparse.Namespace, vault: Path, queries: dict[str, Any], embedder: Embedder | None
) -> int:
    """Each model with each similarity asked for (the configured ones otherwise)."""
    from .eval import answer_runs, comparison_table
    from .nlu.llm import LlmError, check, make_llm

    llms = [llm for m in args.model or [cfg.llm.model] if (llm := make_llm(replace(cfg.llm, model=m)))]
    if not llms:
        print("--answers needs the language model: set [llm] in the config", file=sys.stderr)
        return 2
    reports = []
    ok = True
    with answer_runs(vault, queries, embedder=embedder) as run:
        for llm in llms:
            try:  # load the model first, so loading isn't counted as answering
                check(llm)
            except LlmError as e:
                print(f"--answers needs the language model, which is not reachable: {e}", file=sys.stderr)
                ok = False
                continue
            for level in args.min_similarity or [cfg.embedding.min_similarity]:
                # shown as it's done: a run can take minutes
                reports.append(run(llm, level))
                print(f"answers by {llm.name}, min_similarity {level:.2f}\n{reports[-1].table(verbose=args.verbose)}\n")
                sys.stdout.flush()
    if len(reports) > 1:
        print(comparison_table(reports))
    if reports:
        return 0 if ok else 1
    return 2


def cmd_translate_replies(args: argparse.Namespace) -> int:
    from .nlu.llm import OpenAICompatClient
    from .saying import REPLIES
    from .translate import TranslateError, draft_replies

    cfg = _cfg(args)
    out = Path(args.out) if args.out else cfg.state_dir / REPLIES / f"{args.language}.yaml"
    if out.exists() and not args.force:
        print(f"{out} is already there (maybe checked by someone already); --force replaces it", file=sys.stderr)
        return 1
    client = OpenAICompatClient(args.base_url or cfg.llm.base_url, args.model or cfg.llm.model, timeout_s=60)
    print(f"Translating MyMind's replies into {args.language!r} with {client.name}; this takes a few minutes…")
    try:
        draft = draft_replies(args.language, client)
    except TranslateError as e:
        print(f"No draft: {e}", file=sys.stderr)
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(draft.text, encoding="utf-8")
    print(f"Wrote {out}. Have someone who speaks the language check it; the server uses it after a restart.")
    if draft.to_check:
        print(f"Left in English (the model couldn't keep their placeholders): {', '.join(draft.to_check)}")
    return 0


def cmd_bench_questions(args: argparse.Namespace) -> int:
    from .answering import your_name
    from .nlu.llm import KnowsYou, LlmError, OpenAICompatClient
    from .questions import PLAIN_QUESTION, bench
    from .saying import replies_for

    cfg = _cfg(args)
    model = args.model or cfg.llm.model
    client = OpenAICompatClient(args.base_url or cfg.llm.base_url, model, timeout_s=60)
    try:  # load the model first, so loading time isn't counted
        client.complete_json("Reply with an empty JSON object.", "ready?", {"type": "object"})
    except LlmError as e:
        print(f"{model}: no answer: {e}")
        return 1
    with closing(_mymind(cfg, history=False)) as eng:
        eng.scan()
        you = your_name(eng.index)  # the server's model is told, so this one is
        written = bench(eng.index, KnowsYou(client, lambda: you), args.n, cfg.llm.answer_temperature, args.language)
    say = replies_for(args.language)
    for w in written:
        plain = f"{say(PLAIN_QUESTION, name=w.title)}  (the plain question)"
        print(f"{w.title}\n  {w.question or plain}  [{w.seconds:.1f}s]")
    usable = sum(w.question is not None for w in written)
    seconds = sum(w.seconds for w in written) / len(written) if written else 0.0
    print(f"{model}: {usable} of {len(written)} questions usable, {seconds:.1f}s each")
    return 0


def cmd_bench_hearing(args: argparse.Namespace) -> int:
    from .speech.hearing import HEADER, SENTENCES, recordings, score, write_sentences
    from .speech.stt import make_stt

    cfg = _cfg(args)
    folder = Path(args.folder).expanduser()
    with closing(_mymind(cfg, history=False)) as m:
        m.scan()
        names = m.index.names_by_use(datetime.now().date())
        kinds = {e.name: e.kind for e in m.index.entities()}
        you = {page.title for page in m.index.me()}
    if not (folder / SENTENCES).exists():
        by_kind: dict[str, list[str]] = {}
        for name in [n for n in names if n not in you]:  # "I had coffee with" yourself
            by_kind.setdefault(kinds.get(name, ""), []).append(name)
        made = write_sentences(folder, by_kind)
        if not made:
            (folder / SENTENCES).unlink()
            print("your notes have no people, places or projects to make sentences with yet", file=sys.stderr)
            return 1
        print(
            f"{len(made)} sentences to read aloud are in {folder / SENTENCES}. Record them on each microphone with:\n"
            f"  mymind-client record-sentences {folder / SENTENCES} --microphone desk"
        )
        return 0
    clips = recordings(folder)
    if not clips:
        print(f"no recordings in {folder} yet: make them with mymind-client record-sentences", file=sys.stderr)
        return 1
    print(f"{len(clips)} recordings\n{HEADER}")
    ok = True
    for engine in args.engine or [cfg.stt.backend]:
        backend, _, model = engine.partition(":")
        try:
            stt = make_stt(replace(cfg.stt, backend=backend, model=model or cfg.stt.model))
            stt.load()
        except Exception as e:  # noqa: BLE001 - whatever a speech package raises, the others are still compared
            print(f"{engine}: {e}")
            ok = False
            continue
        for hints in (True, False):
            for microphone, result in score(stt, clips, names, hints=hints).items():
                print(result.row(f"{engine}, {microphone}, {'told your names' if hints else 'not told them'}"))
                if args.verbose:
                    print("\n".join(f"  - {line}" for line in result.mistakes))
    return 0 if ok else 1


def cmd_bench_parser(args: argparse.Namespace) -> int:
    from .nlu.bench import HEADER, load_cases, run_bench
    from .nlu.llm import LlmError, OpenAICompatClient
    from .nlu.parser import Parser

    cfg = _cfg(args)
    cases = load_cases()
    base_url = args.base_url or cfg.llm.base_url
    print(f"{len(cases)} utterances; models at {base_url}\n{HEADER}")
    reports = [run_bench(Parser(None), cases, "phrases only (no model)")]
    print(reports[0].row())
    print(reports[0].breakdown())
    ok = True
    for model in [] if args.rules_only else args.model or [cfg.llm.model]:
        client = OpenAICompatClient(base_url, model, timeout_s=60)
        try:  # load the model first, so loading time isn't counted as parsing time
            client.complete_json("Reply with an empty JSON object.", "ready?", {"type": "object"})
        except LlmError as e:
            print(f"{model:<28} no answer: {e}")
            ok = False
            continue
        reports.append(run_bench(Parser(client), cases, model))
        print(reports[-1].row())
        print(reports[-1].breakdown())
    if args.verbose:
        for r in reports:
            print(f"\n{r.model}: {len(r.failures)} utterance(s) with mistakes")
            for line in r.failures:
                print(f"  - {line}")
    return 0 if ok else 1


def _setup_command(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p = sub.add_parser("setup", help="set MyMind up on this computer, step by step (safe to run again)")
    p.add_argument("--vault", help="where a new server keeps your notes (default ~/MyMindVault)")
    p.add_argument("-y", "--yes", action="store_true", help="take every default without asking")
    p.set_defaults(fn=cmd_setup)


def _vault_and_server_commands(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p = sub.add_parser("init", help="create config, vault, version history and certificate")
    p.add_argument("--vault", help="vault folder (default ~/MyMindVault)")
    p.set_defaults(fn=cmd_init)

    p = sub.add_parser("reindex", help="bring the index up to date with the vault")
    p.add_argument("--full", action="store_true", help="drop and rebuild the whole index")
    p.add_argument("--vault")
    p.set_defaults(fn=cmd_reindex)

    p = sub.add_parser("watch", help="reindex on edits until stopped (the server does this itself)")
    p.add_argument("--vault")
    p.set_defaults(fn=cmd_watch)

    p = sub.add_parser("merge-answers", help="move old interview answers onto the cards they're about (a preview)")
    how = p.add_mutually_exclusive_group()
    how.add_argument("--apply", action="store_true", help="make the changes the preview shows")
    how.add_argument("--undo", action="store_true", help="take back the last --apply")
    p.add_argument("--vault")
    p.set_defaults(fn=cmd_merge_answers)

    p = sub.add_parser("history", help="show the vault's version history")
    p.add_argument("-n", type=int, default=20)
    p.add_argument("--path", help="history of one file (vault-relative)")
    p.add_argument("--vault")
    p.set_defaults(fn=cmd_history)

    p = sub.add_parser("serve", help="run the server")
    p.add_argument("--host")
    p.add_argument("--port", type=int)
    p.add_argument("--vault")
    p.add_argument("--log", help="write output to this file instead of the terminal")
    p.set_defaults(fn=cmd_serve)

    p = sub.add_parser("service", help="start the server when you log in, in the background (or stop doing so)")
    p.add_argument("action", choices=["install", "uninstall", "status"])
    p.add_argument(
        "--at-boot", action="store_true", help="start when the computer starts, with no one logged in (needs sudo)"
    )
    p.set_defaults(fn=cmd_service)

    p = sub.add_parser("backup", help="back up the vault now (the server also does it daily), or check when it was")
    p.add_argument("--to", metavar="FOLDER", help="back up here instead of [backup] dir")
    p.add_argument("--status", action="store_true", help="only say when the last backup was")
    p.set_defaults(fn=cmd_backup)

    p = sub.add_parser("pair", help="show a one-time code for pairing a client")
    p.set_defaults(fn=cmd_pair)

    p = sub.add_parser("devices", help="list or revoke paired devices")
    p.add_argument("--revoke", metavar="NAME")
    p.set_defaults(fn=cmd_devices)


def _question_commands(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p = sub.add_parser(
        "ask",
        help="ask a question and see why each card was found (nothing is saved): from this computer's vault on the "
        "server, from the paired server anywhere else",
    )
    p.add_argument("question", nargs="+")
    where = p.add_mutually_exclusive_group()
    where.add_argument("--local", action="store_true", help="ask the vault on this computer")
    where.add_argument("--remote", action="store_true", help="ask the paired server, even on its own computer")
    p.add_argument("--keywords-only", action="store_true", help="without the embedding model (implies --local)")
    p.add_argument("--no-model", action="store_true", help="answer without the language model (implies --local)")
    p.add_argument("--vault", help="the vault to ask (implies --local)")
    p.set_defaults(fn=cmd_ask)

    p = sub.add_parser("say", help='type instead of speaking, to the server: mymind say "remember that …"')
    p.add_argument("text", nargs="+")
    p.set_defaults(fn=cmd_say)

    p = sub.add_parser("find", help="search the vault by keywords and filters")
    p.add_argument("query", nargs="*")
    p.add_argument("--type")
    p.add_argument("--person", action="append")
    p.add_argument("--place", action="append")
    p.add_argument("--since", help="YYYY-MM-DD")
    p.add_argument("--until", help="YYYY-MM-DD")
    p.add_argument("-n", type=int, default=5)
    p.add_argument("--vault")
    p.set_defaults(fn=cmd_find)


def _install_commands(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p = sub.add_parser("update", help="install MyMind again from where it came from, and restart it")
    p.add_argument(
        "--from",
        dest="source",
        metavar="SOURCE",
        help="install from here instead: a folder, or a git URL (git+https://github.com/haxys/MyMind@dev)",
    )
    p.set_defaults(fn=cmd_update)

    p = sub.add_parser("uninstall", help="stop MyMind and remove it from this computer (your notes are kept)")
    p.add_argument("-y", "--yes", action="store_true", help="don't ask first; settings are kept")
    p.set_defaults(fn=cmd_uninstall)

    p = sub.add_parser("restart", help="restart the server and push-to-talk where they start on this computer")
    p.set_defaults(fn=cmd_restart)


def _evaluation_commands(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p = sub.add_parser("seed-test-vault", help="write the fictional test vault")
    p.add_argument("dest")
    p.add_argument("--year", action="store_true", help="the simulated year, for the harder question set, instead")
    p.add_argument("--force", action="store_true", help="replace dest if it exists")
    p.set_defaults(fn=cmd_seed)

    p = sub.add_parser("eval", help="run the query test set")
    p.add_argument("--vault", required=False)
    which = p.add_mutually_exclusive_group()
    which.add_argument("--queries", help="queries YAML (default: built-in set)")
    which.add_argument("--year", action="store_true", help="the questions about the simulated year")
    p.add_argument("--keywords-only", action="store_true", help="without the embedding model")
    p.add_argument(
        "--min-similarity", type=float, action="append", help="override [embedding] min_similarity; repeatable"
    )
    p.add_argument(
        "--sweep", action="store_true", help="compare ranges of min_similarity and of the margin behind the best"
    )
    p.add_argument("--answers", action="store_true", help="also have the language model answer, and score that")
    p.add_argument("--model", action="append", help="with --answers: model name, repeatable (default: the configured)")
    p.add_argument("-v", "--verbose", action="store_true")
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser("translate-replies", help="draft MyMind's replies in another language, with the local model")
    p.add_argument("language", help="a language code: de, fr, es…")
    p.add_argument("--model", help="model name (default: the configured model)")
    p.add_argument("--base-url", help="OpenAI-compatible server (default: from config)")
    p.add_argument("--out", help="where to write the draft (default: replies/<language>.yaml in the state folder)")
    p.add_argument("--force", action="store_true", help="replace a reply file that's already there")
    p.set_defaults(fn=cmd_translate_replies)

    p = sub.add_parser("bench-parser", help="compare models on understanding what you say (accuracy and speed)")
    p.add_argument("--model", action="append", help="model name, repeatable (default: the configured model)")
    p.add_argument("--base-url", help="OpenAI-compatible server (default: from config)")
    p.add_argument("--rules-only", "--phrases-only", action="store_true", help="only the no-model baseline")
    p.add_argument("-v", "--verbose", action="store_true", help="list each mistake")
    p.set_defaults(fn=cmd_bench_parser)

    p = sub.add_parser("bench-hearing", help="compare speech engines on sentences you've read aloud")
    p.add_argument("folder", help="where the sentences and recordings are; the sentences are written there first")
    p.add_argument(
        "--engine",
        action="append",
        help="mlx, parakeet…, or with a model, mlx:medium.en; repeatable (default: the configured one)",
    )
    p.add_argument("--vault", help="the notes to take names from (default: from config)")
    p.add_argument("-v", "--verbose", action="store_true", help="list each mistake")
    p.set_defaults(fn=cmd_bench_hearing)

    p = sub.add_parser("bench-questions", help="show the interview questions the model would ask first, and how fast")
    p.add_argument("--model", help="model name (default: the configured model)")
    p.add_argument("--base-url", help="OpenAI-compatible server (default: from config)")
    p.add_argument("-n", type=int, default=10, help="how many subjects (default 10)")
    p.add_argument("--language", default="en", help="the language to ask in (default en)")
    p.set_defaults(fn=cmd_bench_questions)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(prog="mymind", description="MyMind: the server and its tools")
    ap.add_argument("--state", type=Path, default=DEFAULT_STATE, help=f"state folder (default {DEFAULT_STATE})")
    sub = ap.add_subparsers(dest="cmd", required=True)

    _setup_command(sub)
    _vault_and_server_commands(sub)
    _question_commands(sub)
    _install_commands(sub)
    _evaluation_commands(sub)

    args = ap.parse_args(argv)
    try:
        code: int = args.fn(args)
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        return 130  # what shells expect after Ctrl-C
    return code


if __name__ == "__main__":
    sys.exit(main())
