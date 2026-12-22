# MyMind: working agreement

A voice-first, local-only personal memory. Design: `docs/MVP-DESIGN.md`. Status and setup: `README.md`.

## Principles (best practices, not law)

- **SOLID, DDD, DRY, Gang of Four** are tools. Use them where they make the code clearer; don't force them.
  - Domain (`core/card.py`, `core/index.py` types) knows nothing about files, HTTP or audio.
  - Layers: `core` imports nothing outside `core` (it defines what it needs, e.g. `core/embedding.Embedder`, and
    `nlu` implements it). `client` never imports `server`; `local.py` is the one bridge, for one-computer setups.
    `net.py` has no dependencies, so a client-only install has it.
  - Swappable parts are Strategies behind a Protocol: STT, TTS and per-platform hotkey interceptors.
  - **Languages:** a voice command is one entry in `nlu/registry.py` (a phrase in `nlu/phrases/en.yaml` is
    optional); anything MyMind says is an entry in `replies/en.yaml`, said with `session.say(...)`. No spoken
    English in code.
  - Inject OS and hardware APIs so the logic is testable without them.
- **TDD from milestone 3 on**: write the failing test first, then the code.
- **Test outcomes, not implementations**: assert what a user, caller or the disk/network would observe, through public
  APIs. No asserting private state, internal return flags or call sequences; no patching module internals (inject a
  fake at the boundary instead).
- **Name people by role in tests**: the test vault's sound-alike people (`FRIEND`, `NICKNAME`, `MISHEARD`,
  `NEIGHBOR`… in `testdata/seed.py`) are what name tests are about; refer to them by role, so a name changes in one
  place. Incidental names can stay literal.
- **Test only our own code**: don't test libraries (FastAPI, SQLite, dulwich, watchdog…). Fakes stand in for hardware
  and OS APIs; real local services (TLS server, SQLite, git) are fine where they're the outcome being checked.
- **Breathing**: inhale (features, scope), then exhale (cut what doesn't work, fix bugs, tighten, refactor). Plan an
  exhale after each milestone.

## Hard rules

- **Local-only and offline.** Nothing may require the internet at runtime. Cloud is opt-in, later.
- **No saved recordings.** Speech becomes a transcript, and transcripts can be revised. Audio is kept only behind the
  hidden `audio.keep = true` opt-in, or briefly in the client's offline queue until uploaded.
- **Markdown is the source of truth.** The index is derived and rebuildable; edits from anywhere (Obsidian included)
  must re-index.
- **Git**: work on `dev`; never commit to `main` (the owner PRs `dev` → `main`). Don't open PRs unless asked.

## Documentation

Write as if the project were already public.
- `README.md`: what MyMind is, requirements, setup, usage, links. No progress notes or test results.
- `CHANGELOG.md`: user-facing changes under `[Unreleased]`, concise ([Keep a Changelog](https://keepachangelog.com)).
- **Versions** follow [Semantic Versioning](https://semver.org). What it promises to keep working: the commands,
  the settings, the server's API and how notes are stored. Each `dev` → `main` PR bumps the version (`pyproject.toml`
  and `src/mymind/__init__.py`, then `uv lock`) and turns `[Unreleased]` into a dated release heading. Before 1.0: minor for features and breaking changes,
  patch for fixes. From 1.0: major for breaking changes.
- `docs/testing.md`: testing beyond the automated suite (hardware checks, the release walkthrough) and benchmarks.
- `docs/`: design.
- Never name the owner's devices, accounts or personal details anywhere committed. Describe hardware by kind
  ("a 16 GB Apple Silicon server", "a Windows client"). Personal scratch notes go in `.scratch/` (ignored).

## Quality gate (all must pass)

Run it before every push to `dev`. CI runs the same on pull requests and on `main`, not on pushes to `dev`.

```bash
uv sync --extra server --extra client --group dev
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy src
uv run pytest -n auto --cov=mymind
```

- ruff and mypy (strict) at zero findings. A `noqa` or `type: ignore` carries its reason on the same line.
- Coverage floor 85% (hardware-bound `client/tray.py` and `client/audio_io.py` are excluded; the hardware checks in
  `docs/testing.md` cover them).
- Tests must not import pynput, Quartz or sounddevice at module level (CI has no display or audio).
