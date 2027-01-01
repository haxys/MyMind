# MyMind: MVP Design (draft)

*Working title. A voice-first, local-only personal memory system: a wiki for your brain that you reach with push-to-talk.*

---

## 1. Purpose

Expand personal recall with a system you can **talk to** to store and retrieve your own experiences and thoughts. Each answer points back to the cards you actually wrote, so you can open them, follow links, and add to them.

It combines:
- **Notecard System / Zettelkasten**: small atomic cards in your own words, linked with a stated reason.
- **Wiki**: people, places and projects get their own pages, with backlinks.
- **RAG**: a hybrid of structured, keyword and semantic search over the cards.
- **Voice**: push-to-talk in, short speech out, full detail on screen.

## 2. Principles

1. **Local-only, no internet needed.** Everything runs on your own machines. With the internet down, it all still works across your home network. Cloud models are a later opt-in, never required.
2. **Push-to-talk only. Nothing is ever "always listening."** The microphone is open only while push-to-talk is active (tapped on, closing automatically after a timeout; or held, if you choose hold mode), like a communicator badge. The menu-bar icon always shows when it is listening.
3. **One server, many clients.** One always-on computer, the server, holds the data and runs the models. Every device, the server included, reaches it through a client. The parts are kept modular so storage or models could move later without a rewrite.
4. **Plain files are the source of truth.** Markdown with YAML frontmatter and `[[wikilinks]]`. You can open the vault in Obsidian, but you don't need Obsidian.
5. **The index can be thrown away.** SQLite holds derived data only. Delete it, rebuild it, and lose nothing.
6. **Cite, don't make things up.** Every answer comes from specific cards and names them. The model never writes "memories."
7. **You can edit everything; the system never edits your words behind your back.** Transcripts, summaries and entity pages are all yours to change, in the app or in any editor. The system writes only what you asked for or approved, and it never overwrites text you have edited.
8. **Everything stays consistent.** A change anywhere (spoken correction, app edit, Obsidian edit) propagates: affected summaries and entities are refreshed or flagged as stale, and full-text search, vectors, links and backlinks are updated automatically (§7.1).
9. **Confirm before writing a link.** Small models suggest links. You approve them.
10. **Models are swappable.** Every model is set in config and reached through a standard interface. Only the embedding model is pinned.
11. **Nothing is lost.** The vault has automatic version history (§6.1), so any edit, by you or by the system, can be undone.

## 3. MVP scope

### In scope
- **Server** on an always-on home computer (reference hardware: a 16 GB Apple Silicon Mac): vault, index, models, version history, HTTP/WebSocket API, web UI
- **Client** (menu-bar / tray app) for macOS and Windows, with Linux supported where the desktop has a tray: push-to-talk shortcut, mic, speaker, status icon
- Push-to-talk on a configurable two-key shortcut: tap to start, tap to stop (default), or hold-to-talk as an option, with audio chirps on open and close
- Local speech-to-text on the server, with your vault's names given to the recognizer as hints
- Local LLM intent parsing, with output constrained to a JSON schema
- Intents: **remember, recall, link, open, follow, back, confirm/cancel, correct, undo**
- Card creation: transcript plus a suggested atomic summary, title and entities (editable)
- People/place/project pages, created automatically and confirmed by you
- Hybrid retrieval: metadata filter, full-text search (FTS5), vectors, then rank fusion
- Spoken reply (short) plus a web UI served by the server (full cards, links, backlinks, basic editing, history)
- A text input box in the web UI, used as a debug path through the same pipeline
- Folder watcher, so edits made outside the app are reindexed
- Automatic version history of the vault (git), with "undo" built on it
- Recordings are **not** kept: each one becomes a transcript, which you can revise, and the audio is discarded
- Device pairing and encrypted connections between clients and server
- Offline capture queue: if the server can't be reached, the client holds the clip until it has been uploaded and transcribed, then deletes it
- Seeded test vault and query test set from day one (§15)

### Out of scope (but the design leaves room for them)
- Phone client: a web app (PWA) with an on-screen push-to-talk button (§16, it needs HTTPS)
- Access away from home (Tailscale)
- Offloading models to another machine (e.g. the server using a GPU laptop's Ollama when it's on)
- Syncing copies of the vault between machines
- Cloud model tier
- Spaced resurfacing ("a year ago you wrote…")
- Synthesis answers that summarize across many cards. Added once retrieval accuracy is measured (§9)
- Automatic imports (calendar, photos, etc.)
- Wake word: **never**, per principle 2
- **Stretch goal: opt-in speech-to-text on the client.** A client transcribes locally and sends text instead of
  streaming audio (through the existing text endpoint), so captures away from home become text at once instead of
  queued clips. Windows: Whisper locally (faster-whisper, fast on an NVIDIA GPU). macOS/iOS: Apple's on-device recognition,
  once the client is a packaged app (Apple requires a bundle that declares the speech-recognition permission). Trade-off:
  different recognizers make different mistakes, so the server stays the default. Natural home: milestone 7

## 4. Interaction model

**Badge loop:**
1. Tap the push-to-talk shortcut. A chirp plays, the menu-bar icon turns to *listening*, and recording starts.
2. Speak.
3. Tap it again. A second chirp plays, the icon turns to *thinking*, and the audio goes to the server for speech-to-text, parsing and action.
4. The icon turns to *speaking*. The spoken reply is short: a title plus one line. The web UI (if open) shows the cards.

### Push-to-talk shortcut
- **Defaults:** `⌘ Shift Space` on macOS, `Ctrl Shift Space` on Windows and Linux. **Configurable** in the tray menu or config file.
- **Tap mode (default):** tap once to open the mic, tap again to close it. No sustained pressing, which matters for anyone with joint or hand issues, and it's easier for longer dictation. The mic **closes automatically after 60 s** (configurable), with a warning chirp 5 s before, so a forgotten tap can't leave it open.
- **Hold mode (option):** the mic is open while the whole shortcut is held, and releasing any key in it closes the mic. Some people prefer it for quick questions.
- **Stop on silence (option, off by default):** the mic closes by itself after about 2 s of silence, so a capture takes a single tap. Off by default because it can cut you off while you pause to think.
- Any shortcut works, including a single key or a mouse button, for anyone who finds two-key combinations difficult.
- **The shortcut is consumed**, not passed on to the app in front. Otherwise `Ctrl Shift Space` would also type a non-breaking space in Word, for example.
- **Conflict check:** if the OS refuses to register the shortcut (already taken), the tray icon shows a warning and asks for a different one. Conflicts with shortcuts inside individual apps can't be detected reliably, so you can change it anytime.

### Menu-bar / tray icon
The client's main interface. It's always visible and needs no window.

| State | Icon |
|---|---|
| Idle | outline |
| Listening | solid red |
| Thinking | amber |
| Speaking | blue |
| Needs confirmation | blue with "?"; the next push-to-talk is the answer |
| Server unreachable | grey with a slash; captures are queued (§12) |
| Error / no model | grey with "!"; Tier 0 mode (§12) |

**Menu:** current status and the last answer · Open MyMind (web UI) · Push-to-talk: tap / hold · Pause push-to-talk · Queued captures (n) · Settings · Quit.

macOS also shows its own orange mic indicator whenever the mic is open, a check that's independent of MyMind.

### Focus
The **focus** is the card most recently shown to you on that device. Pronouns and phrases like "that," "this," "link it" and "go deeper" refer to the focus. Navigation keeps a stack, so "back" works. Each device has its own session (focus stack and pending confirmations), and a device's tray client and its web UI share it.

### Example exchanges

```
You:    "The other day I watched a movie with Annabel. What was it?"
MyMind: "Wednesday the 17th: Arrival, with Annabel."
        [UI: card "Watched Arrival with Annabel" + 2 related cards]

You:    "That reminds me of the Lisbon trip, when we got lost in Alfama."
MyMind: "New card: 'Lost in Alfama.' Link it to the Lisbon 2023 trip,
         and to Arrival as 'reminded me'?"
You:    "Yes."
MyMind: "Done."

You:    "Remember that Sam recommended the book Piranesi."
MyMind: "Saved: 'Sam recommended Piranesi.' Sam's page updated."

You:    "Open Annabel."
MyMind: "Annabel: 14 cards. Most recent, Arrival, on the 17th."
```

### Confirmations
Asked for new links, new people/place pages, and unclear references (*"The 2023 or the 2025 Lisbon trip?"*). The answer can be spoken ("yes", "no", "the second one") or clicked in the UI. Low-risk actions (saving a new card with no links) need no confirmation. You can always say "undo."

## 5. Architecture

```
 CLIENTS (any device, including the server itself)
┌──────────────────────────────┐   ┌──────────────────────────┐
│ mymind-client (tray app)     │   │ Web UI (browser)         │
│  push-to-talk shortcut       │   │  cards, links, history,  │
│  mic capture → Opus          │   │  editing, debug text box │
│  playback (reply audio)      │   │  (phone: later, §16)     │
│  tray icon + menu            │   └────────────┬─────────────┘
│  offline capture queue       │                │
└──────────────┬───────────────┘                │
               │  HTTPS + WebSocket, paired-device token
               ▼                                ▼
┌────────────── mymind-server ────────────────────────────────────┐
│  API (FastAPI): /capture  /query  /session  /cards  /events (WS)│
│        │                                                         │
│        ▼                                                         │
│  STT backend (whisper.cpp | mlx-whisper | faster-whisper |       │
│               parakeet)                                          │
│        ▼                                                         │
│  Intent parser (rules first, then LLM with JSON schema)          │
│        ▼                                                         │
│  Sessions (per device: focus stack, pending confirmations)       │
│        ▼                                                         │
│  Core: vault I/O · indexer · retrieval · linker · provenance     │
│        ▼                                                         │
│  Response builder ─► TTS (Piper) ─► audio stream back to client  │
│                   └► UI events over WebSocket                    │
│                                                                  │
│  Watcher (watchdog) ─► reindex on edits                          │
│  History (dulwich)  ─► auto-commit vault changes                 │
│                                                                  │
│  Model backends: Ollama (LLM and embeddings)                     │
└──────────────────────────────────────────────────────────────────┘
        │                         │
   vault/ (markdown + .git)   .mymind/index.sqlite (derived)
```

**Thin clients.** Clients run no models. They record, send the audio, and play back the reply. That keeps client setup trivial and makes the server the only place where models need managing. Audio is streamed as raw 16 kHz PCM (about 32 KB/s); on a home network that adds only milliseconds.

**Modularity hooks** (interfaces in the MVP, single implementation each):
- `Storage`: vault path and file I/O. Today it's a local folder; a synced folder later needs no change to the core.
- `LLMBackend` / `STTBackend` / `TTSBackend` / `Embedder`: each chosen in config, each reachable by URL where possible, so a model can live on another machine.
- `Transport`: clients only know the server URL and their token. Swapping LAN for Tailscale later is a config change.

**Editing in Obsidian from another machine:** share the vault folder from the server (e.g. macOS File Sharing or SMB) and open it as a vault. The watcher on the server sees those edits like any other. Obsidian is optional; the web UI covers basic editing.

## 6. Data model

### Vault layout (on the server)
```
vault/
  cards/      2026-12-19-1430-watched-arrival-with-annabel.md
  people/     Annabel.md
  places/     Lisbon.md
  projects/   ...
  inbox/      raw captures waiting to be processed (queued uploads, future imports)
  audio/      only if the hidden `audio.keep = true` opt-in is set; empty by default
  .git/       automatic version history (§6.1)
  .gitignore  ignores audio/
.mymind/      (server state, outside the vault)
  index.sqlite
  config.toml
  devices.json  paired clients (token hashes, names, last seen)
  tls/          server certificate
```

### Card
```markdown
---
id: 01JFQ3K8Z2W7 # ULID: stable across renames
type: event # event | thought | fact | quote | recommendation | ...
created: 2026-12-19T14:30:00-05:00
occurred: 2026-12-17 # when it happened (may differ from created)
people: ["[[Annabel]]"]
places: []
bring_up: false # only on a note you don't want brought up: replays and interviews skip it
tags: [movie]
source: voice # voice | text | import
device: laptop # which client captured it
---
# Watched *Arrival* with Annabel

Atomic summary, in my own words: one idea per card.

## Links
- [[Lost in Alfama]]: reminded me; same sense of time folding back on itself.
- [[Annabel]]

## Raw capture
> The other day I watched Arrival with Annabel, and the way it plays with time…
```

Rules:
- **`## Raw capture` is the transcript, and you can edit it** to fix mishearings ("Andy," not "Annabel"). The system never changes it on its own. A correction then flows through to the summary, entities, links and vectors (§7.1).
- **Links store a reason** as `- [[Target]]: why`. A bare link is allowed but discouraged.
- **A task says whether it's done.** A card of type `task` has `due` (the day, if it has one) instead of `occurred`, and
  `done`: empty while it's still to do, then the day it was done. An empty field rather than a status word, because
  Obsidian shows it as a date to fill in. A task with no `done` at all (made before the field was, or by hand) is
  *unknown*, never open: reading out something long finished as a promise is worse than leaving it out.
- **`occurred` and `created` are separate fields.** "The other day" questions search `occurred`. For queued captures, `created` is when you spoke, not when the server received it.
- Filenames are `date-time-slug.md`, using only characters every OS allows (so the vault stays portable). Links resolve by title, then aliases, then `id`.
- Line endings are always LF, written via `pathlib`.

### 6.1 Version history

The vault is a git repository on the server, managed by MyMind with `dulwich` (pure Python, so **no git install is needed**). It stays an ordinary repository, so `git log` and Obsidian Git plugins work with it too.

- **When it saves a version:** after each system action (one commit per remember, link or correct, with a readable message such as `remember: Watched Arrival with Annabel [laptop]`), and after outside edits once the watcher sees 30 s of quiet (one commit per batch, e.g. `external edit: cards/…arrival….md`).
- **"Undo"** reverts the most recent system commit *from your device*. If other edits came after it, you're shown the diff and asked first. The web UI shows each card's history, and any version can be restored.
- **Only markdown is versioned.** `.mymind/` lives outside the vault. Version history is what makes transcript corrections safe: any earlier wording can be restored.
- **No remote.** Nothing is pushed anywhere. History is not a backup (see §16).
- Commits never block the voice loop: they run in the background after the reply.

### Entity page (person, place, project, topic)
```markdown
---
id: 01JFQ2...
type: person
aliases: [Belle, Annabel M.]
---
# Annabel

Free-form notes about Annabel.
```
A topic page (`topics/`) is for anything that isn't a person, place or project. One person page may carry `me: true`:
the person using MyMind. The model is told that name is you, so a note about someone else isn't read back as
about you.

Backlinks are computed by the index and shown in the UI. They are **not** written into the file, to keep files clean and avoid unnecessary changes.

## 7. Index (SQLite, derived)

```sql
notes(id PK, path, title, type, created, occurred, body, raw, mtime, hash)
derived(note_id, field, source_hash, output_hash) -- provenance of generated fields (§7.1)
own_writes(path, hash, written_at)                -- lets the watcher ignore our own saves
entities(id PK, note_id FK, kind, name)           -- people/places/projects
aliases(entity_id FK, alias)
note_entities(note_id, entity_id)
links(src_id, dst_id, reason, kind)               -- kind: explicit | mention
notes_fts USING fts5(title, body, raw, content='notes')
note_vec(note_id, vec BLOB)                       -- float32, unit length (as built: no sqlite-vec)
meta(key, value)                                  -- embed_model, schema_version
```

- `meta.embed_model` is checked at startup. If it doesn't match the configured model, everything is re-embedded.
- The index is rebuilt from the vault with `mymind reindex`. Incremental updates are keyed on `mtime` and `hash`.
- **Every section counts.** Whatever is under a card's headings is searched by keyword and by meaning, read to answer
  questions, and counted when judging how sparse a card is.
- **Embedding unit:** a passage. A card's summary and transcript are one, each section another, all under the card's
  title (a passage over 2,000 characters is split). A card is as close to a question as its closest passage.

### 7.1 Change propagation

Everything is arranged in two layers that depend on the file:

```
file (transcript, summary, title, frontmatter, links)   ← you edit here, anywhere
  │
  ├─ Layer A: generated content (LLM)  — title, summary, extracted entities
  │     refreshed only when safe (see rules below)
  │
  └─ Layer B: index (deterministic)    — FTS rows, vectors, links, backlinks,
        entity/alias tables. Always rebuilt automatically, no questions asked.
```

**Triggers:** any change to a vault file, whether through the web UI, a voice correction, Obsidian (local or over the file share) or another editor. The watcher (`watchdog`) sees it, waits for 2 s of quiet (Obsidian saves continuously while you type), compares the content hash, and processes the file only if it really changed. Writes the system made itself are recorded in `own_writes` and skipped, so a save can't set off another save in a loop. On startup, a full scan catches anything edited while the server wasn't running.

**Layer B (always automatic):** re-parse the frontmatter and links, update the FTS rows, re-embed the card, and recompute backlinks. This is cheap (a re-embed takes milliseconds), so it happens on every real change.

**Layer A (generated content), protected by provenance:** each time the system generates a field, it records a hash of its input (`source_hash`) and of what it wrote (`output_hash`).
- **Input changed, output untouched by you:** regenerate automatically. *Example:* you fix "Annabel" to "Andy" in the transcript; the summary you never edited is rewritten to match.
- **Input changed, but you have edited the output:** never overwrite. The card is marked **stale** and the UI offers "regenerate summary from the corrected transcript?" with a diff.
- **Entity changes need confirmation.** Re-extraction proposes "remove Annabel, add Andy?" because changing who is on a card changes links and backlinks.

**Corrections also improve recognition.** When you correct a name, the system offers to add it to the speech recognizer's hint list, or as an alias ("Andy" is a different person from "Annabel", or another spelling of the same person). Voice works too: *"No, that was Andy, not Annabel"* becomes a `correct` intent on the focus card's transcript.

**Renames and moves:** a card is matched by its frontmatter `id`, not its path, so moving or renaming a file in Obsidian keeps its index entry and links. Changing a note's title in the web UI rewrites every link that led to it, in the text and in the frontmatter. In the text, each still shows the words it did: `[[Alice]]` becomes `[[Alice Reyes|Alice]]`, `[[Alice|this example]]` becomes `[[Alice Reyes|this example]]`. The people, places, projects and topics listed in the frontmatter get the new title alone (`[[Alice Reyes]]`). No alias is made, so the old name is free for someone else.
- *The file is renamed too* if it's a page or is named for its title, because Obsidian finds pages by file name. If another page has that file, the save is refused. Cards named for their date keep their file. A page whose file doesn't match its title (an About Me page still in `Me.md`) is put right the next time it's saved in the web UI, title changed or not; MyMind knows your page by `me: true`, not by its file.
- *One history entry* holds the title, the file and the links, so one undo takes them all back. The note's history continues from before the rename; a new page with the old name starts its own.
- *A link that could have meant another note* of the same name is left alone. A person or place listed in the frontmatter is matched by its kind first.
- *A title changed in an editor* takes the links along as well, but the file keeps its name, since the editor has it open. (Obsidian updates links itself when a file is renamed there.)

**Deletions:** the card is removed from the index. Links pointing to it are shown as broken in the UI, not silently removed.
Deleting by voice ("delete this", "delete the page for Annabel") or with the web UI's Delete button is one history
entry, so "undo" (or the web UI's Undo) brings the note back. Voice always asks first, even on a phrase match: a
misheard "delete" costs more than a yes. The text stays in the version history; erasing it for good is not offered.

## 8. Intents (the parser's output contract)

The LLM fills in a JSON schema (Ollama structured outputs, or llama.cpp grammars). Phrase patterns for your
language ("remember…", "yes/no", "undo") are a fast path: when one matches, the LLM isn't asked what
you meant. Which intents exist, and how the model chooses between them, is set out in §8.1 (milestone 10) and §8.2 (milestone 11).

```jsonc
// remember
{ "intent": "remember", "text": "...", "type": "event",
  "occurred": "the other day", "people": ["Annabel"], "places": [],
  "link_to_focus": false, "link_reason": null }

// recall
{ "intent": "recall", "question": "what movie did I watch with Annabel",
  "filters": { "type": "event", "people": ["Annabel"], "tags": ["movie"],
               "when": "the other day" },
  "semantic_query": "watched a movie with Annabel" }

// "that reminds me of…"  =  remember + link_to_focus
{ "intent": "remember", "text": "...", "link_to_focus": true,
  "link_reason": "reminded me" }

// control (§8.2: navigation and editing are in the web UI)
{ "intent": "agree" }   // or "decline", while a yes-or-no question waits
{ "intent": "delete", "target": "the dentist note" }
{ "intent": "undo" }
```

**Time expressions are resolved in code, not by the LLM.** The model copies the phrase ("the other day", "last spring", "around Thanksgiving"). A resolver (`dateparser` plus a small table of fuzzy phrases) turns it into a window, measured from when you spoke: "the other day" means 1–10 days ago, "recently" means up to 30 days. Small models get date arithmetic wrong.

**Entity names are resolved in code.** Fuzzy matching against names and aliases, using rapidfuzz plus phonetic matching (Double Metaphone), so "Anabel" finds Annabel. Unclear matches trigger a confirmation question.

**As built in milestone 3:**
- The model returns only short fields (title, type, time phrase, names, tags), never the card's text, so its reply
  stays a few dozen tokens: that is most of the latency. The summary is your own words with "remember that…" removed;
  a model-written summary would cost seconds for a one-sentence memory.
- A rule's certainty beats the model's guess (an "Idea: …" stays an idea). Rules also catch questions, "open…",
  "that reminds me…", "link this…", "undo" and yes/no, so those never wait for the model.
- Names match by title, alias or a name used on an earlier card (known), then by spelling and a light sound-alike
  normalisation, so "Anabel" is offered as Annabel (a guess, to confirm). Anything else is new and offered a page.
- The card is saved before any question: saving is low-risk, and questions come one at a time, per device. Saying
  something other than yes/no drops the open questions. No time phrase means it happened when you said it.
- Card types: event, thought, fact, quote, recommendation, idea, task. Projects aren't extracted from speech yet.
- The model's time phrase and names are kept only if they were actually said: small models invent both
  ("the other day" for a timeless fact). A plan's bare weekday ("call the dentist on Monday") means the coming one.
- **Undo is never triggered by the model alone**, only by a rule or a confirmation: in the benchmark a 7B model read
  "Hmm, hang on a second" as undo.
- Default model: `gemma4:e4b` on a computer with 16 GB of memory or more, else `bonsai-2:9b`, chosen when the config is
  first written (measured in `docs/testing.md`). Before that, `llama3.2:3b` (since milestone 9).
  The 7–8B candidates then parsed as accurately but took 2–3 s instead of ~1.3 s. Milestone 6 chose `llama3.1:8b` because the 3B model answered questions by
  repeating the note; in daily use the 8B model's delay mattered more, so 3B came back.

### 8.1 Understanding and answering in any language (milestone 10)

Before milestone 10, what you could say was fixed by a list of English patterns in code (`nlu/rules.py`), and the model
only chose between five things (remember, recall, open, link and undo) or "other". Every other command, from "back"
to "interview me", existed only as an English pattern. That ties features to English words: another language can't
use them, and each new feature needs both a pattern and an edit to the model's menu.

**Each intent is declared once, in a registry** (`nlu/registry.py`). An entry gives:
- its name and a one-line description of what a person means by it; the model chooses by the description;
- its slots ("target", "title", "wrong"/"right", "name"…), each kept only if it was actually said, as today with
  names and time phrases;
- when it can apply: always, only while a yes-or-no question waits (yes, no), or only during an interview (skip,
  stop, "that wasn't an answer"). Commands about the card being talked about (link, rename, fix, follow) are always
  offered, so "rename it…" with nothing open gets "open a card first" rather than being saved as a note;
- whether it changes what's saved in a way you'd want to see first (undo, "that's wrong", rename, fix);
- how it becomes an `Intent` value.

The model's prompt and JSON schema are built from the registry, and offer only the intents that can apply right
now, so the menu stays short (15 choices outside an interview; six since §8.2). Adding a feature is one registry entry
and its handler; a phrase is optional.

**Phrases become per-language data files** (`nlu/phrases/en.yaml`; English is the only one shipped; the format is
described at the top of that file). Each entry is
an intent, one or more regular expressions whose named groups fill its slots, any fixed slot values ("Idea: …" sets
the type to idea) and its condition (for example, a leading "yes, …" counts only while a question waits). The file
for `stt.language` is loaded; with the language left to auto-detect, the shipped files are. Regular expressions
rather than a template language: only a few people will write these files, and the patterns already need
alternation, optional words and case rules that a template language would have to reinvent. A broken file (an
unknown intent or slot, a bad pattern) is refused when it's loaded. The yes and no intents are named `agree` and
`decline`, because YAML reads a bare `yes` as true.

**Order:** the phrase file first (instant), then the model. So in English nothing gets slower for the phrasings that
work today; anything the phrases miss, in any language, goes to the model, which now knows every intent. With no
model running, the phrase file is all there is (tier 0, §12); a language without one then understands nothing but
saved notes. A memory's details are still filled in by the model either way, and a question's names and time
phrase are still matched in code.

**A model's guess at a change is confirmed, not refused.** Before milestone 10 a command that undoes, removes or
links something was acted on only when a rule matched, because a 7B model once read "Hmm, hang on a second" as
undo. Now, when the model (not a phrase) picks undo, "that's wrong", rename or fix, MyMind asks first, naming what
would change ("Undo remember: Watched Arrival?", "Take back The spare key is under the blue pot?"), and does nothing
without a yes; saying anything else drops it. A link is always offered as a question anyway. A phrase match acts at
once, as before.

**Which language.** `stt.language` is the server's language, and each paired device can be given its own (the
Devices tab, or `PUT /api/devices/{name}/language`), so two people in one home can each use theirs. It picks the
speech recognition language, the phrase file, the reply file and the voice. Whisper's `.en` models only hear
English, so another language needs a multilingual model (`small`, `medium`); settings refuse the mismatch. "Auto"
(Whisper detects the language of each utterance and MyMind answers in it) can follow; it won't be the default,
because detection is unreliable on one- or two-word commands ("ja", "back"), which are most of what's said.

**Replies in your language.** Every spoken reply moves out of code into a per-language reply file
(`replies/en.yaml`), one entry per message with named placeholders ("I couldn't find {target}."), plural forms
where a number is said (chosen by the language's plural rules), the language's way of saying a date ("Thursday the
17th"; ordinals by its ordinal rules) and of turning "my" in your notes into "your". Weekday and month names, plural
rules and lists come from Babel's offline locale data. Interview questions are reply entries too, and are kept as
answered by their entry, so a question answered in one language isn't asked again in another. Loading a reply file checks that it has every message and the same placeholders as English, so a gap
is caught at start-up, not mid-sentence. What the model writes follows the language too: card titles and tags, the
"My notes don't say" answers of §9, and interview follow-ups are asked for "in the language they spoke". Your own
words are never translated: a card keeps what you said.

**A language is answered in when it has a reply file.** Only English ships. `mymind translate-replies <language>`
drafts one with the local model, once, into `replies/` in the state folder (where your own reply files go, ahead of
the shipped ones), for someone who speaks the language to check. Each reply is translated on its own and must keep
its placeholders, or it stays English and is listed at the top of the draft; plural forms are the ones the language
has. It drafts no phrase file: a small model writing regular expressions would do more harm than good, and the
model understands the language without one. A device can be set to any language; until its reply file exists, it
is understood in its language and answered in English. Drafting at runtime instead (translating each reply as it's
spoken) was rejected: it adds a model call to every reply, and mistranslations would differ each time and never be
reviewed.

**Voices.** Each language needs a voice: `[tts] voices = { de = "Anna" }` maps a language to a macOS voice or a
Piper `.onnx` file (Piper has voices for about 30 languages); a language without one uses `tts.voice`.

**Time phrases and search.** English keeps its own table of fuzzy time phrases ("the other day", "recently"). In
other languages the model copies the time phrase, as it does in English, and `dateparser` resolves it in that
language ("vorgestern", "am 3. Dezember"); it is weaker than the English table (it misses "hace dos días", and
knows no spans such as "recently"), and without a model nothing finds a time phrase, so a question in another
language isn't narrowed by when. A time-phrase table in each language's phrase file is the fix, when someone writes
one. Search's stop words stay English: one vault can hold several languages, and a stop word missed only makes a
keyword search a little broader. The default embedding model, `nomic-embed-text`, is mostly English: for another
language, choose a multilingual one (`bge-m3`) in settings. Changing it re-embeds every card, as it does today.

**What stays English:** the model's own instructions (models follow English instructions best, whatever language
you speak), the code, logs and the web UI's labels. The web UI can follow later, using the same reply files.

**Costs:**
- About 1.4 s more (on `llama3.2:3b`, the measured cost of one model call) for each command the phrase file doesn't
  catch. In English that is only unusual phrasings; in a language with no phrase file it is every command, "yes"
  and "back" included. A phrase file for that language removes it.
- A longer prompt (every intent's description). Ollama reuses the cached system prompt, so this should cost little;
  the benchmark will show it.
- More choices for a 3B model to confuse. The context filter keeps the list short, and the parser benchmark gains
  cases for the new intents and cases in other languages (at least German and Spanish), so accuracy is measured per
  language and per path (phrase or model) before the default changes.

- Babel becomes a dependency (pure Python and data, offline).
- Each new language needs a reviewed reply file and a voice before it's offered; until someone writes them, only
  English is supported. The software no longer stands in the way.

**Build order** (test-first, each step pushed on its own): (1) the registry, with the model's prompt and schema built
from it and the parser choosing from every intent; (2) the English phrase file, replacing `rules.py` with the same
behaviour (its tests become the phrase file's tests); (3) confirming the model's guesses at changes; (4) a
language per device; (5) the English reply file, replacing the strings in code, with Babel for lists,
dates and plurals; (6) voices, time phrases, stop words and the model's output language per language; (7)
`mymind translate-replies`; (8) benchmark cases in other languages and a phrase/model breakdown; (9) docs. Steps 1–3
change how commands are understood; 4–7 make answers follow the language. A German test language file (written
by hand, in the tests only) proves the whole path without shipping German.

### 8.2 A short menu, with nothing hidden (milestone 11)

Milestone 10 left the model choosing from 15 commands, and a third of them were about "the card being talked about"
(open, follow, back, link, rename, fix, "delete this"). That context lives only in MyMind: after a night's sleep you
can't know which card it still has in mind. Most of what's said to MyMind is quick notes and questions; browsing,
editing and linking are easier in the web UI, where you can see what you're changing. So voice keeps what needs no
hidden context, and the model's menu shrinks to match.

**What the model chooses from:** remember, recall, undo, "that's wrong", delete (a note you name), "ask me something" and "other";
during an interview, also skip and stop. Seven choices most of the time, instead of 15. While a yes-or-no question
waits, the menu is remember, recall, yes, no and other: in the benchmark the 3B model read "I'd rather not" and
"better leave it" as delete or undo. Yes and no stay two choices: merged into one with a yes/no field, the 3B model
answered "no" to plain yeses ("fo sho", "ja, gerne"). In any language, words ending in a question mark are a
question, with no phrase file or model needed. Each description carries a short example in English.

**What goes:**
- *Open, follow, back, link, rename, fix and "make a page"* leave voice. The web UI does all of them. "Show me X" is
  a question ("what do I know about X?"), answered from the notes like any other.
- *"That's wrong"* and the interview's *"that wasn't an answer"* become undo: each meant "take back what you just
  did". Undoing an interview answer asks its question again. (Revised: they are an intent of their own, *wrong*, which
  acts only if the last thing that happened added something. After an answer, "that's not right" is about the answer, and
  undoing would remove a note that has nothing to do with it. "Undo" goes further back.)
- *"My name is…", "call me…", "…that's me"*: telling MyMind about yourself is remembering. The model marks a memory
  as being about you (an `about_me` field on remember, not a menu choice), and the card is linked to your About Me
  page: the person page marked `me: true`, made (titled "Me", in your language) the first time it's needed. Your
  name is one fact among many. The web UI's **About me** opens that page to edit, title included; interview
  answers about you land there the same way.
- *"Delete this"*: delete needs a name ("delete the note about the dentist"), and is always asked first. "Delete
  that", just after saving it, is undo.

**Added since: hearing notes again, and keeping some quiet.** *Replay* ("take me back to…") reads notes one at a time, in
your own words; "next" and "stop" are the interview's. *Keep quiet* ("don't bring this up") sets `bring_up: false` on a
note. It needs no memory of what MyMind has in mind: "this" counts only during a replay or an interview, or within five
minutes of the last thing said, and the reply names the note. It's done at once if the note is plain, as undo takes it
back, and asked first if the model guessed or the note was only searched for. Replays and interviews must both respect
it, and so must anything later that speaks up by itself (`Index.kept_quiet`).

**Undo names what it takes back, unless it's fresh.** Undo still takes back your device's latest change, but if that
change is more than five minutes old, MyMind first says what it would undo and waits for a yes. A model's guess at
undo is asked first whatever its age, as before.

**What stays from "the card being talked about":** "that reminds me…" still links a new note to what MyMind just
said, because it's always offered as a question that names both cards.

**Yes and no** need no list of every way to agree: the phrase file catches the common ones, and anything else said
while a question waits goes to the model ("yes, thank you", "fo sho", "lieber nicht"). The benchmark has cases for
it.

**Considered and not chosen:** a two-step menu (first "new, change or undo", then a sub-menu). Each step is another
model call (about 1.4 s on `llama3.2:3b`), a wrong first step can't be recovered by the second, and with six choices
one step is already short. If voice editing returns, it can come back as one "change something" choice with its own
second-step menu, so only those rarer commands pay for the second call. English-only phrase shortcuts for the
removed commands were also left out: they'd work in one language only.

**Build order** (test-first): (1) "that's wrong" and "that wasn't an answer" become undo; (2) undo asks first when
the change isn't fresh; (3) one yes-or-no choice, and benchmark cases for the ways to say it; (4) About Me: the
`about_me` field, the page, and the web UI's About me; (5) open, follow, back, link, rename, fix and "make a page"
leave voice; (6) delete by name only; (7) docs and benchmark.

## 9. Retrieval

1. **Filter** on structured fields: type, people, places, tags, and the `occurred` time window. A filter is a soft boost if it would return 0 results.
2. **Score** with FTS5 (BM25) on the question, and vector similarity on `semantic_query`.
3. **Combine** the two rankings with reciprocal rank fusion. Boost cards connected to the current focus.
4. **Answer:**
   - One clear top result: speak a template (date, title, people). No LLM call.
   - Several results: speak "I found 3; the most likely is…" and list them in the UI.
   - Synthesis questions ("what did I think about X over the years?"): **not in the MVP.** The answer is "I found 7 cards about X," with the cards listed in the UI. Post-MVP, the LLM writes a summary **using only the retrieved cards**, citing card ids. That waits until §15 shows retrieval finds the right cards, because a summary of the wrong cards just sounds convincing.
5. Nothing found: say so. Don't guess.

**As built in milestone 4:**
- **No model on the recall path.** Questions are recognised by rules (or classified by the model when rules can't
  tell); the time phrase is found and resolved to a window of days in code, and names are matched exactly against
  the vault's titles and aliases. Fuzzy matching would turn a question about Andy into one about Annabel.
  This also keeps the model's ~1.3 s out of every answer.
- **Narrowing relaxes, but never the people:** names and time window first, then without the window (misheard or
  misremembered), then without the places (one may be mentioned in passing: "the garage behind the office"), whose
  names are then words to find like any other, among the cards about no place at all: those about the place named
  were just ruled out, and another place's card would be a wrong answer. People are never dropped: their names matched the vault exactly, so
  anyone else's card would be a wrong answer. Within a name's cards, meaning is compared on the question without the
  name, which would otherwise dominate the embedding (every card about Andy looks like an answer to any question about her). A window matches when a card happened *or* when it was written down ("what did I note on the 15th?").
- **Don't guess:** a card found only by meaning needs `min_similarity`; one found by keywords must contain more than
  half of the question's words (everyday verbs count a quarter), or just one, not an everyday verb, if a name already
  narrows the search.
  Words that only ask for a list ("list every", "show me all") don't count. The closest card must clear
  `min_similarity`; the others found by meaning must be within 0.1 of it, and at most 0.05 under `min_similarity`.
  A question that is only a name or a date ("what did I do yesterday?") lists the cards that fit.
- **Spoken answer (revised after trying it):** the model reads every card found, best first, as far as they fit its context, in date order (if two disagree, the later one holds), and those are listed (each with its date already in
  words, and what was said) and answers the question in a sentence or two from all that bear on it, using only those cards, or says
  `found: false`, spoken as "My notes don't say." Date and title alone weren't answers: "who is my wife?" got the
  title of the note that held the answer. This is also a second check after `min_similarity`: a related card that
  doesn't hold the answer is refused. A card that clears `min_similarity` and that both searches put first is then read out,
  flagged as unsure ("I'm not sure that answers it, but the closest note says: …"). Sharing words isn't enough for that,
  nor is being close in meaning, which some card is to any question. It's never done for a question about what you think or feel. Costs one model call (~1.3 s with `llama3.2:3b`). If the model doesn't
  reply in time, the answer says so and reads the closest note. Without a model, the top
  card's summary is read back as you said it ("My wife is Ana."), never its title, which names the topic
  and may carry the model's additions; the date leads for events and tasks or a "when" question.
- **Answers are said as you.** MyMind is your memory, not an assistant, so an answer's "I" is the person on the About
  Me page, and "you" in a question means them too. Speaking for you makes a guess sound like a memory, so an opinion or
  feeling is given only if a note states or plainly shows it. What MyMind needs from you (confirmations, interviews)
  still says "you", so it's clear who is to answer; understanding speech is unchanged.
- **Which day:** when the cards an answer cites are all from one day, code (not the model) adds it: "That's from March
  3rd." For a task, or anything still to come, it's the day it was written down. Left out if the answer already says
  when, or comes from a page, which is written over time.
- **What is still to do** is read from the `done` field by code, not answered by the model, so nothing open is missed and
  nothing finished is listed. The model only says that this is what was asked (`nlu/asked.py`). The soonest due comes
  first, those with no date last, three at a time, and only those about anyone the question names. If none is, the
  question is answered from the notes as usual, which may say what became of it.
- **Tasks that don't say whether they were done** are offered after the open ones, to go through one by one. Each is
  marked only on a yes or no, as a change of its own that undo takes back. A yes writes `done: true`, since nobody said
  which day.
- **Closing a task:** when a saved note shares a word with an open task, one short model call asks whether the note says
  it was done; if so, you're asked before it's marked. Notes that share no word with one cost nothing.
- **A reminder in passing:** an answer about someone may end with the first open task that lists them: one at most, once
  a day on each device, and not in `mymind ask`. This is the only time a task is brought up unasked.
- **Follow-ups:** for one minute after a question, the next one on that device may lean on it ("And who was with me?").
  The model is given both questions and the answer, says whether the new one needs the one before, and if so writes it
  out in full; that is then searched and answered like any other, with the earlier answer's cards read too. It costs
  one short model call, only within that minute. The earlier question is held in memory, never written to disk, and is
  dropped as soon as anything but a question is said. This is the one exception to §8.2's "nothing hidden": you
  have only just heard what it leans on, and it can't change a note.
- **Counting is done by code.** A small model given many notes miscounts them, but is nearly always right about one. So
  for "how many" and "when last":
  1. One short model call says which kind of question it is and what one of the things counted would be ("I went climbing
     with Theo"). The language's phrase file says which questions are worth that call; in a language without one, all
     are. A number that a note states ("how many tablets…") is no count, and is answered as usual.
  2. The search gathers every card that may tell of it, with a looser similarity cutoff. Whom the question names and its
     time are strict, by the day it happened; a place is only a word to find, since not every card says where.
  3. The model is asked about each card by itself, likeliest first, with its people, places and tags: what does it
     tell, and is that one of the things counted? Asked only for a yes or no, a small model says yes to notes about
     something else. Eight noes in a row end it, and so do 40 seconds, and then the answer says "at least".
  4. Code adds up the yeses, taking copies of one memory as one, and says the latest day. If the model stops answering,
     it says so and gives no number: one that may be short would sound just as sure. If no card counts, the question is
     answered as usual.

  By voice, more than five cards to check are announced with "Let me count." It's sent as reply audio like any other,
  marked `interim`, so an older client simply plays it.
- **Lists are only as long as the search:** "list every film" names those among the cards found. A complete list from
  a big vault would need its own way of answering, from the structured fields rather than the closest cards.
- **Asking what you think of someone or somewhere** shares no word with its answer ("she's wonderful"), so it finds
  their page first, then cards using the question's words, then their other cards, closest in meaning first.
- **Earlier spoken answer:** the top card, by template: date and title. "I found 3…" is left out: the fused list
  nearly always holds several, so it would be said on every answer. Instead every answer carries the ranked cards
  (up to 5), each with its cosine similarity to the question, computed for keyword hits too, so one scale ranks them
  all. Clients show the list; retrieval is imperfect, and the scores let you judge the matches.
- Pages for people and places are not answers (they're for "open", milestone 6). Focus boosting waits for focus.
- **Embeddings** come from the same OpenAI-compatible server as the language model (Ollama, `nomic-embed-text`), not
  an in-process library: one model manager, no extra runtime, no first-run download from a second source. The cost:
  while Ollama is down, search is keyword-only. Vectors are stored in SQLite and compared with numpy (a personal
  vault is small enough to scan in milliseconds), so no SQLite extension is needed. New and edited cards are embedded
  in the background, so saving never waits for the model.

## 10. Voice pipeline

| Stage | Where | Choice | Notes |
|---|---|---|---|
| Push-to-talk | client | OS hotkey registration (consumes the shortcut); release detection only needed for hold mode | macOS: Accessibility / Input Monitoring + Microphone permissions |
| Capture | client | `sounddevice`, 16 kHz mono → Opus | The mic stream is opened only while push-to-talk is active, and closed otherwise. Not just ignored: closed, so the OS mic indicator is accurate |
| Upload | client → server | streamed while you speak | The server can start work before the closing tap |
| Speech-to-text | server | `whisper.cpp` (Metal) or `mlx-whisper`; Parakeet v3 optional | Vault names passed as hints, those used most and most recently first |
| Text-to-speech | server → client | macOS `say` (default on a macOS server: built in, no download), Piper (option), Kokoro (later) | Streamed back per sentence, so playback starts at the first one |
| Chirps | client | Two short WAVs | Open and close; also an error tone. Played locally, so they're instant |

**Latency target:** under 2.5 s from the closing tap to the first spoken word, for single-result recall, on any client on the home network.
- Speech-to-text, about 5 s of audio: ≤ 0.8 s (partly overlapped with speaking, thanks to streaming upload)
- Parsing (rules first; LLM ≤ 1.0 s when needed)
- Retrieval: ≤ 0.1 s
- Text-to-speech, first audio: ≤ 0.4 s
- Network on the home LAN: ≤ 0.05 s

Models stay loaded in memory (Ollama `keep_alive`, speech-to-text model loaded once).

**Recordings are not kept.** Audio exists only in memory while it's being transcribed; the transcript (which you can revise, with git history behind it) is the record. A client that can't reach the server holds its clip only until it has been uploaded and transcribed, then deletes it. For debugging speech recognition there is an undocumented opt-in, `[audio] keep = true` in the server config, which saves clips as Opus in `vault/audio/` (never versioned).

## 11. Models and config

All models run on the **server** in the MVP. LLM calls go through an **OpenAI-compatible client**: Ollama by default, or LM Studio, llama.cpp server or mlx-lm server. Since every backend is reached by URL, a model can later be moved to another machine (e.g. a laptop with a GPU) by changing one line.

| Component | Reference server (16 GB) | Approx. memory |
|---|---|---|
| Language model | `gemma4:e4b` (`bonsai-2:9b` below 16 GB) | ~12 GB as Ollama reports it |
| Speech-to-text | whisper `small` (`medium` if accuracy needs it) | ~0.5–1.5 GB |
| Embeddings (pinned) | `nomic-embed-text` via Ollama | ~0.3 GB |
| Text-to-speech | macOS `say` (or a Piper voice) | ~0.1 GB |
| Server process | Python, SQLite, web | ~0.5 GB |
| **Total** | | **~13–14 GB**: fits a server that does little else; otherwise choose `bonsai-2:9b` |

Candidate parser models (to benchmark in milestone 3, not decided): Qwen 2.5/3 7B Instruct, Llama 3.1 8B Instruct.

```toml
# server: .mymind/config.toml
vault  = "~/MyMindVault"   # not ~/MyMind: on macOS that is the same folder as a ~/mymind code checkout
listen = "0.0.0.0:8443"        # or a specific LAN interface

[llm]
base_url = "http://localhost:11434/v1"
model    = "gemma4:e4b"           # with 16 GB of memory; bonsai-2:9b with less
context_tokens = 4096             # what the model server lets it read and write at once; more reads more notes
answer_temperature = 0.5          # how freely answers are worded; understanding speech is always at 0

[stt]
backend = "whispercpp"         # whispercpp | mlx | faster-whisper | parakeet
model   = "small.en"

[tts]
backend = "say"               # say | piper
voice   = ""                  # say: a system voice name; piper: path to a .onnx voice

[embedding]                    # pinned; changing it triggers a full re-embed
base_url = "http://localhost:11434/v1"
model    = "nomic-embed-text"
min_similarity = 0.55          # a card found only by meaning must be at least this close (per model)
```

```toml
# client: client.toml (per device): ~/Library/Application Support/mymind on macOS, %APPDATA%\mymind on
# Windows, ~/.config/mymind on Linux
server   = "https://server.local:8443"
device   = "laptop"
# token and pinned server certificate are stored in the OS keychain after pairing

[ptt]
shortcut         = "cmd+shift+space"   # Windows/Linux default: "ctrl+shift+space"
mode             = "tap"               # tap | hold
tap_timeout_s    = 60                  # auto-close in tap mode
stop_on_silence  = false
```

## 12. Degradation tiers

- **Tier 0, no LLM running:** intents from the phrase file for your language (§8.1) ("remember…", "find X", "undo") plus full-text search still work (vector search too if only the language model is down; with Ollama down entirely, keyword search only). Cards save the transcript with a placeholder title, and summaries are filled in later when a model is available.
- **Tier 1, local LLM:** full intent parsing, summaries and entity extraction. *This is the MVP target.*
- **Tier 2, cloud LLM:** post-MVP, opt-in, with a clear indicator in the UI whenever it is in use.
- **Server unreachable** (laptop away from home, or the server is off): push-to-talk still records. The client saves the clip locally, the icon shows "queued (n)", and a chirp confirms it was saved. When the server is reachable again, the queue is uploaded in order and processed as `remember` captures with their original timestamps. Recall isn't available while disconnected, and the client says so out loud instead of failing silently.

## 13. Tech stack

**Shared:** Python 3.12, managed with **uv**. A single repo with a `server` package and a `client` package.

**Server:**
- `fastapi` + `uvicorn` (HTTPS, WebSocket); web UI is plain HTML/JS (htmx-level complexity)
- FTS5, embeddings stored in SQLite and compared with `numpy` (as built: no `sqlite-vec` or `fastembed`, see §9)
- `pywhispercpp` | `mlx-whisper` (Mac), `faster-whisper` (CUDA, for later offload)
- macOS `say` for speech output; `piper-tts` optional
- `httpx` (OpenAI-compatible calls), `pydantic` (intent schema)
- `python-frontmatter`, `watchdog`, `dateparser`, `rapidfuzz`, `python-ulid`
- `dulwich` (git history without a git install)

**Client:**
- `pystray` (menu bar / system tray on macOS, Windows and Linux)
- Hotkeys: `pynput` with OS-specific interception so the shortcut is consumed (macOS event tap, Windows low-level keyboard hook); *verify per OS in milestone 2*
- `sounddevice`, `soundfile`/libsndfile (Opus), `numpy`
- `httpx` + `websockets`, `keyring` (token storage)
- Installed with uv (`uv tool install`), which brings its own Python, so no computer needs a Python setup (§14, milestone 8)

**As built in milestone 5 (first part):**
- **Plain HTML, CSS and JavaScript** served by the server from the package, nothing loaded from elsewhere (it works
  offline, and the Content-Security-Policy allows only the server itself). Notes are shown as text, never as HTML.
- **A browser is a paired device.** It signs in with a pairing code like any client; its token lives in an HttpOnly,
  Secure, SameSite=Strict cookie that scripts can't read. Changes from a browser must also carry an `X-MyMind`
  header, which a page on another site can't add. Signing out unpairs it. Apps keep using the bearer token.
- **Edits are checked against the version they started from**: if the file changed meanwhile (an interview
  answer, Obsidian, another browser), both changes are kept: line by line in the text, field by field in the
  frontmatter. If they change the same part, the save is refused rather than overwriting it. Every save and restore is one history entry naming the
  device. Paths outside the vault's notes (`..`, `.git`, non-markdown files) are refused.
- **Live settings** cover the swappable parts: speech recognition, voice, language model, embeddings and the
  similarity cutoff. A change is tried before it's applied (the model loads, or answers a probe); if any part of
  it fails, nothing changes and the old part keeps working. Then it's written into `config.toml` (with `tomlkit`, so
  comments stay). Vault, host and port need a restart and are only shown.
- **Card view:** a small markdown renderer in the page that builds only text nodes (headings, lists, quotes, code,
  bold, italics, `[[wikilinks]]`), so a note can't inject HTML or scripts. Links resolve by title, alias or filename
  like everywhere else; a link to a note that doesn't exist yet is shown greyed out. Backlinks include cards that
  list the note in `people`/`places`/`projects`, newest first. Editing is the raw markdown.
- **Still to do in milestone 5:** pairing from the tray client's own window (moved to milestone 7, with the client
  GUI). Confirmations work by typing yes or no in the say box; buttons for them, and focus, come with milestone 6.

**As built in milestone 6 (first part):**
- **Rules only.** Open, follow, back, link and undo are recognised by rules. The model may say "open" (the words are
  then searched for), but never links or undoes on its own.
- **Finding what you name:** the exact title, alias or file name first, then the card a question with those words
  would find. "Follow" matches the open card's links (people, places and `[[links]]`) exactly, then loosely
  ("Lisbon" for "Lisbon 2023 trip").
- **Focus per device**, with a back stack. Opening, answering and saving all move the focus.
- **Links are asked first**, then written to the card's `## Links` with their reason, as one history entry.
- **Undo is per device and step by step.** Every system change's history entry ends with the device name; undo
  reverts that device's latest entry not yet undone (an undo entry records what it undid). If any file in it was
  changed since, nothing is undone, rather than losing that change.
- **Pages count.** Every note is embedded, pages included. A search narrowed to a name includes that person's or
  place's own page; a page with no text of its own is never an answer. Cards rank before pages that are
  only a line or two within each search, so one that only shares a word ("book club") doesn't beat the card that holds
  the answer; a page with sections (interview answers, say) holds memories, and ranks like a card.
- **It knows who's asking.** Only you can ask, so every request to the model, whatever it's for, says who you are (the
  title of your About Me page, once it's your name), and it reads that page with every question, beside what
  the search found. When the search found nothing ("Who am I?" has no words to look for), it reads the latest cards
  about you too, and only then says it couldn't find anything.

**As built in milestone 6 (second part, correct):**
- **"No, call it …"** renames the focus card; **"that was X, not Y"** replaces Y with X (whole words, any case) in
  its transcript, summary and title, and in its people, places and projects. A new name is offered a page, as when
  remembering. Both are rules only, one history entry each, and undoable.
- **Provenance lives on the card**, not in the index, so it survives a rebuild: `generated: {from, summary}` holds
  short hashes of the transcript the summary was made from and of the summary as made. On every index of a card:
  transcript unchanged, nothing to do; transcript changed and summary untouched, the summary is remade (by the same
  rule-based summarizer that made it); summary edited by you, the card is **stale** and kept as is. Cards without
  the field (written before, or by hand) are never touched.
- **Stale in the web UI** is a banner with "Rewrite summary from the transcript" (asks first; your summary stays in
  the history). No diff yet: the history shows both versions.
- A voice fix also corrects the summary; it is claimed as generated again only if it was generated before.
- Other `##` sections on a card (your own) are kept verbatim when the system rewrites it.

**As built in milestone 7 (first part, start at login):**
- **Login, not boot,** on every OS, with no admin rights: the server needs the user's models (Ollama runs per
  user) and vault, and a boot-time service would run as another user. A home server that must survive a power cut
  uses automatic login; on Linux, lingering starts the user's services at boot.
- One Strategy per mechanism, each writing a file or registry value and asking the system to start it now:
  LaunchAgent (`KeepAlive` on crash only), systemd user unit (`Restart=on-failure`), XDG autostart for the Linux
  tray client (it needs the desktop session), and the per-user Run key on Windows (no restart on crash; Task
  Scheduler's 261-character command limit ruled it out for paths inside a virtual environment).
- The job runs this install's own Python (`pythonw` on Windows, so no console window) with `-m mymind…`, so
  nothing depends on `PATH`. Non-default settings folders (`MYMIND_STATE`, `MYMIND_CLIENT_DIR`) go with it.
- Output goes to a log file (`--log`); a log over 5 MB is set aside at start, so two are kept at most.

**As built in milestone 7 (second part, pairing from the client):**
- **A page in the browser, not a window.** Not every Python has a GUI toolkit (Tk is missing from many Linux and
  Homebrew builds), and every system has a browser. The client serves the page on 127.0.0.1 at a URL with a
  one-time secret; requests must carry it in a JSON body (a cross-site form can't) and the page's own `Host` (DNS
  rebinding can't). It closes after pairing, cancel, or 15 minutes.
- Two steps, as in the terminal: reach the server and show its certificate's fingerprint, then pair with the code.
  The fingerprint is shown beside every new code, on the server's terminal and in the web UI, to compare against.
- An unpaired `mymind-client run` opens the page and then starts the tray; the tray menu pairs again and the app
  switches servers in place. No discovery yet: you type the server's name (mDNS would remove that step).

**As built in milestone 7 (third part, reconnect):**
- The client checks `/api/status` every 30 s while idle (not during a capture), and retries at 2 s doubling to 60 s
  while it gets no answer, so the icon is honest before you talk. A refusal (unpaired) stops the fast retries and
  shows "pair again" in the menu.
- When the server answers, saved clips go up one at a time, oldest first, through the normal capture protocol with
  their spoken time and `"speak": false` (no text-to-speech, nothing read out). A clip is deleted once its reply
  comes back. A clip the server rejects is kept and retried later; a network failure stops the round.
- A saved clip is handled like any capture, not forced to "remember": a question asked offline gets its answer
  in the menu's last reply. Offline, the client says it saved the capture with a chirp, not speech (there's no
  speech without the server).

**As built in milestone 7 (fourth part, backups):**
- **MyMind backs up, rather than only checking.** Only macOS has a backup whose state an app can read (Time
  Machine, via `tmutil`); on Windows and Linux a pure check could only say "unknown". So the server mirrors the
  vault's git repository (every branch, full history, via dulwich: no git install) into `vault.git` in a folder you
  choose, with `config.toml` and a README on restoring. Device tokens and the index aren't copied: pair again,
  and the index rebuilds.
- Daily while the server runs, checked hourly, so a drive plugged in now and then is caught. The folder must exist:
  never creating it keeps an unplugged drive's mount point from filling up the system disk.
- The latest of MyMind's backup and Time Machine's (when the vault isn't excluded) is "the last backup". Over
  `warn_after_days` (7), or none, it's in `/api/status`, shown as a banner in the web UI and a line in the tray
  menu (the server may have no screen). No sound, no pop-up.

**As built in milestone 7 (fifth part, one computer and the first start):**
- **The first start never waits.** An unpaired client starts the tray at once, disconnected; captures queue as when
  the server is away. A setup page opens with three choices: just this computer, look on the network, or an address.
- **Just this computer:** a client on the server's computer, run by the same user, reads the server's state folder
  (`MYMIND_STATE` or `~/.mymind`): its port and certificate. The server answering on 127.0.0.1 (or its configured
  address) is trusted only if it presents that exact certificate, which replaces comparing fingerprints. The
  client makes a one-time code there and pairs through the server, as any client does, so only the server writes
  `devices.json`. Anyone who can read that folder could already pair, so nothing new is exposed.
- With no server here, the page sets one up (a config listening on 127.0.0.1 only, vault, certificate) and starts
  it with start-at-login, then pairs as soon as it answers (up to two minutes; a failure points at its log). A
  client-only install says to install the server instead.
- The client also tries the server on this computer in the background (with the reconnect backoff), so it pairs
  by itself whenever one appears; the page notices and says so. This is the start of milestone 8's one-machine
  default.

**As built in milestone 7 (sixth part, discovery):**
- The server announces `_mymind._tcp` over mDNS/DNS-SD (python-zeroconf, no internet) with its port, version and
  certificate fingerprint, as "MyMind on <computer>". Not when it listens on 127.0.0.1, nor with
  `[discovery] announce = false`. A server that can't announce (multicast blocked) carries on.
- An announcement proves nothing: the page lists what answered, then the usual flow fetches the real certificate
  and asks you to compare its fingerprint with the server's own display before the code.
- A paired client that has failed to reach its server for a while (once the retries reach a minute) looks for the
  server announcing the certificate it pins, and moves to that address, keeping its token. A changed IP address
  no longer means pairing again.

**Milestone 7 wrap-up:** the full test set run keyword-only in development (91% top-1, as before; the misses need
the embedding model) and the parser's rules-only baseline unchanged at 69% of intents. The model-backed runs, and
the hardware checks in [testing](testing.md), are for the server.

**As built in milestone 8 (setup, install scripts, launcher, update, uninstall):**
- `mymind setup` asks how the computer will be used (just this computer; shared with other devices at home; server
  only; client only, which is all a client-only copy offers) and, for a new server, where the notes go. Anything
  else has a default, and `--yes` takes them all.
- A new config uses the speech package that is installed (MLX, then whisper.cpp, then faster-whisper); on a later
  run, a configured package that has gone is replaced by one that is there. Models are checked on the model server
  (`/v1/models`); with Ollama's command present, missing ones are downloaded on request.
- The server and push-to-talk start now and at login; on one computer, push-to-talk is paired with no code. Run
  again, it keeps the config, changes the host only between this-computer-only and everyone-at-home (an address of
  your own choosing is kept), restarts the server only if it changed a setting (the host, the speech package or the model address: the server
  reads its settings when it starts), and never starts a second tray.
- Installing a systemd unit again restarts it, as launchd already did, so a changed setting takes effect.
- Over SSH the suggested use is a server only (there's no screen for a tray); choosing it removes push-to-talk
  from that computer. Setup waits for the server to answer (up to two minutes) before pairing, and points to its
  log if it doesn't. The speech models load in the background, so a first-time download doesn't hold the server up.
- A server only, or one set up over SSH, starts at boot with no one logged in: on macOS a LaunchDaemon (root-owned
  plist in /Library/LaunchDaemons, `UserName` you, installed with sudo); on Linux the systemd user unit with
  lingering on (`loginctl enable-linger`, with sudo if need be). Windows has no such mode yet: a server there runs
  once you log in. Setup removes the other kind of start, so two servers never compete for the port. A start the
  system refuses is reported with its reason (launchctl's 125 is "no one is logged in at this Mac's screen").
- Its models must be there at boot too. When the model server is Ollama on this computer, setup checks first: a
  LaunchDaemon already running `ollama` is left alone; otherwise one is installed that runs `ollama serve` as you
  (your `~/.ollama`, so the models you have), started now unless an Ollama is running, which it replaces at the
  next restart. One already starting at boot on another port (its `OLLAMA_HOST`) is offered, and if you agree,
  MyMind's model addresses move to it: two Ollamas would each hold their own models in memory. One set up but not
  answering is named, with its file. A login-time start by another tool (`brew services`) is pointed out, not
  changed. On Linux, only
  Ollama's own system service is checked for. This happens before the models are checked, so they're checked on it.
- `setup.sh` (macOS, Linux) and `setup.bat` (Windows, running `setup.ps1`) install uv if need be, then MyMind
  from their own folder (or `MYMIND_FROM`, a folder or git URL) with `uv tool install`, Python 3.13 and the
  speech extras for the hardware (MLX on Apple Silicon, whisper.cpp on an Intel Mac, faster-whisper and Piper
  elsewhere; `client` for push-to-talk only), then run `mymind setup`. On Windows they first stop the copy installed
  last time, whose files are in use otherwise.
- Each start at login or boot reports whether it starts this very job (`Status.current`: the same program,
  arguments and settings). Setup sets up again one that doesn't, so a newly installed copy takes over from the
  last; it also starts a server or tray that isn't running.
- `mymind update` runs `uv tool upgrade mymind --reinstall-package mymind` (the copy's source and extras are in
  the receipt uv keeps in its environment), or, with `--from`, `uv tool install` from there with the same extras;
  then `mymind restart`, in a new process so it's the new code, starts again whatever is set to start here: the
  server the way it's set up (at login first, as on Linux both ways are one systemd unit), and the tray after
  asking a running one to quit over its control socket. On Windows, what runs from the copy is stopped first, and
  the `mymind` programs (the running one included) renamed aside, since Windows lets a running program be renamed
  but not replaced; any uv didn't write again (an upgrade leaves those on the PATH) are put back, and a failed
  update restarts what was stopped. With `--from`, uv makes the whole environment again, its Python included, so
  on Windows that runs in a new PowerShell window once `mymind` has exited, and restarts MyMind there. Scripts for
  PowerShell are built in one place (`powershell.py`): values as literals, the script sent encoded.
- `mymind uninstall` asks first, then removes every start of the server (both ways) and the tray, quits a running
  tray, removes the launcher, and on Windows stops what still runs from the copy (a Run key isn't a service, so
  removing it stops nothing). Settings (the state folder and the client's) go only if you say so, never when the
  notes are inside them; notes are never deleted. Last, `uv tool uninstall mymind`; on Windows from a detached
  PowerShell a few seconds later, as a running program can't be deleted. A copy run from its source folder says
  to delete the folder. Ollama, and a boot-time start setup gave it, are left and pointed out.
- Push-to-talk on a computer is one thing to set up, restart or remove (`client/here.py`): its start at login, its
  launcher, and the tray running. Setup, `restart`, `uninstall` and choosing a server only all go through it, so
  removing push-to-talk also quits a tray that's running.
- A missing package's hint fits how MyMind was installed: the setup script again for a copy uv installed, `uv sync`
  in a source folder.
- With push-to-talk, setup also makes a launcher that runs the same command as the login start: on macOS
  `~/Applications/MyMind.app` (a shell script as its executable, `LSUIElement` so there's no Dock icon, its own
  icon and microphone text, so permission prompts can name MyMind); on Windows a Start-menu shortcut made through
  PowerShell; on Linux a `.desktop` entry. A tray started while one runs sees it on the control socket and exits.

## 14. Milestones

1. **Server skeleton:** vault read/write, card format, index build (FTS + metadata), folder watcher with incremental reindex (§7.1 layer B), git history (§6.1), CLI `mymind reindex` / `mymind find`. **Seeded test vault and query test set written now** (§15), so every later milestone is measured against them.
2. **Voice round-trip, client to server:** server speech-to-text and text-to-speech endpoints; tray client with the push-to-talk shortcut (tap by default, hold optional, consumed, configurable), icon states, capture, streaming upload, playback; device pairing and TLS. The transcript is spoken back. **Test from the server itself and from macOS and Windows clients over the LAN; measure latency and name accuracy.** *If the speed or accuracy isn't good enough, we find out here, before building anything else.*
3. **Remember:** rule-based plus LLM parsing, cards created from speech, entities extracted with confirmation. Benchmark candidate parser models.
4. **Recall:** vector index, time and name resolvers, rank fusion, spoken template answers.
5. **Web UI:** card view, links and backlinks, focus, confirmations, basic editing, history and restore, debug text box. Also: each answer's ranked cards with their similarity; **live configuration** (models, voice, thresholds) without editing TOML; **pairing from the GUI** (show the code on the server, enter it in the client).
6. **Link, navigate and correct:** "that reminds me…", open/follow/back, correct/undo, provenance tracking and stale-field prompts (§7.1 layer A).
7. **Hardening:** offline capture queue, reconnect behaviour, full test-set run, backup setup check (§16). Also: **run as a background service** and **start at login/boot**, for the server (launchd on macOS, a startup task or service on Windows, systemd on Linux) and the client (no terminal needed).
8. **Easy install:** one command to copy and paste per system (`setup.sh`, `setup.bat`) installs uv if need be,
   then MyMind with the speech package that suits the hardware (`uv tool install`), and runs `mymind setup`: how
   the computer will be used, models, start at login or at boot, pairing on one machine. `setup` also makes a
   launcher (a small `.app` on macOS, a Start-menu shortcut on Windows, a `.desktop` entry on Linux); `mymind
   update` and `uninstall` complete it. **One machine is the default.** Double-click installers that wrap the same
   commands, and signing them, can follow later; they need the owner's developer accounts.
9. **"Ask me a question":** an interview for getting your life into MyMind. It only starts when you ask ("ask me
   something", "interview me"): MyMind never speaks up on its own, so it can't ask when you're not ready or not there.
   - **What it asks about:** the sparse parts of the vault: notes with little written and few links, those mentioned
     most first (a trip page five cards point to, holding two sentences, comes before a long journal entry). The
     model writes each question from the note and what links to it, so questions fit the note instead of repeating a
     fixed list; follow-ups build on what you just said. Without a model, fixed questions about simple gaps.
   - **It keeps going by itself.** After each answer it asks a follow-up on the same subject (at most two), then
     moves to another sparse part of the vault; you never have to say "ask me another".
   - **Answers go on the card they're about.** An interview fills in the notes you have, so Annabel's page itself says
     how you met: the question, the day and your own words are added under `## Interview`, in the order you gave them
     (a person or place with no page gets one). People and places you mention are linked from the card, and new ones
     are offered pages as usual. Nothing already written there changes, and the model never writes on a card, so undo
     is one simple step. Name confirmations come before the next question. (Until 0.6 each answer was a card of its
     own: the card asked about stayed sparse, and the answers were asked about in turn. `mymind merge-answers` moves
     those onto the cards they're about.)
   - **It knows what you've said.** The model reads the note and an excerpt of each note linked to it, either way.
     A question already answered on any of them isn't asked again.
   - **It stays on its subject.** Linked notes are background, so the model doesn't ask what you've said there; they
     aren't what it asks about, whether it's a person, a place, a project, an event or an idea. Of another page the
     model sees only what mentions the subject. Each question it writes is checked by asking it, separately, "is this
     question about the subject?" (what is it mainly about, then yes or no). One that strays, or repeats, is sent back
     once with the reason; after that the plain question is asked.
   - **Telling answers from other things:** your next push-to-talk is taken as the answer only if the model judges
     that it answers the question; otherwise it's handled as usual (a question, a note, "open…") and the interview
     question stays open. The reply says how an answer was filed ("saved as your answer about meeting Annabel");
     "that wasn't an answer" files it as an ordinary note instead.
   - **Your control:** "skip" (or "next") moves to another question, and that subject isn't asked about again for a
     while. "Stop", "that's enough" or "not now" ends the interview at any point. With no reply for a couple of
     minutes it ends quietly, and the tray shows it's no longer waiting.
   - **As built, with a model (0.4):** every note is scored (1 + notes linking to it) / ((1 + words / 25) × (1 +
     links out)), a person or place listed on a card counting as a link. The best not resting is asked about; the
     model sees its title, type, text and up to ten linked notes (300 characters of each), plus this subject's
     questions and answers so far, and writes one question at `[llm] answer_temperature` in the listener's language, or "" when there's nothing more to ask
     (the subject then ends). A question that isn't one spoken question (no "?", two sentences, over 25 words, a note
     number) or a model that doesn't reply gives "Tell me something about …" instead, as does a question too vague to mean much ("What does … mean to you?"). Asked subjects
     rest 30 days, like skipped ones; the answers on them make them less sparse anyway. `mymind
     bench-questions` shows the first questions the model would ask, and how fast.
   - **As built, without a model:** the gaps are people named on two or more cards whose notes don't say how you met (family, by
     name or a page starting "Cousin…", is asked for a memory instead), places with fewer than two cards, and events
     that don't say when they happened; the three kinds take turns. Each subject has a first question and two fixed
     follow-ups. A question counts as asked once answered, so one left by "stop" or silence comes back later;
     answered questions and resting subjects (30 days) are kept in `interview.json` in the state folder. What a rule
     recognises ("open…", "undo", a question ending in "?") is never taken for an answer; other words go to one
     model call that both judges the answer and fills in the card's details, and without a working model they are
     the answer. The quiet end is timed with the device's own clock, and replies carry `waits_s` so the tray stops
     waiting when the server does. "Skip" still means "no" while a name or link waits for a yes or no.
10. **Any language (§8.1):** every intent declared once in a registry the model chooses from; English rules become
    an optional phrase file; a model's guess at a change is confirmed before it's acted on; spoken replies, voices,
    time phrases and search follow the language you speak, set per device.
11. **A short menu (§8.2):** voice keeps notes, questions, undo, delete by name and interviews; navigation and
    editing move to the web UI; telling MyMind about yourself fills your About Me page.

Stretch: `mymind voices`, listing the voices available (macOS system voices and downloaded Piper voices) to choose from; client-side speech recognition (§3).

## 15. Evaluation

- **Built in milestone 1, run at every milestone after.**
- **Seeded test vault:** about 150 realistic fictional cards (events, thoughts, recommendations), about 20 people with some similar-sounding names (Annabel, Andy, Amy), recurring places, and spread-out dates, so time and name resolution are actually tested.
- **Query test set:** about 50 questions, each with its expected card(s), stored as typed text *and* as recordings. Track top-1 and top-3 accuracy.
- `mymind eval` runs the set and prints a table, so regressions show up when models or ranking change.
- **Name accuracy:** recordings that include the vault's names, scored on whether the right entity was matched. Recorded on each client's mic, since laptop mics differ.
- **Latency:** per-stage timings (client and server) logged for every interaction, shown in a debug panel.

## 16. Risks and open questions

- **The server is a single point of failure, and git history is not a backup.** If the server's drive dies, every memory goes with it. *Recommendation:* automatic backups to an external drive (e.g. Time Machine on macOS; works offline), plus an occasional encrypted copy kept somewhere else. MyMind warns in the tray if the vault hasn't been backed up in N days (it can read Time Machine's status on macOS). *As built:* MyMind also backs up itself, to a folder you choose (milestone 7).
- **Consuming the shortcut** differs by OS. Tap mode only needs key presses, which every OS's standard hotkey API reports, so the default is the easy case. Hold mode also needs releases: macOS needs an event tap (Accessibility / Input Monitoring permission), and Windows a low-level keyboard hook, because its standard hotkey API doesn't report releases. Linux under Wayland restricts global hotkeys heavily; X11 works. *Verify in milestone 2; Linux may need a desktop-environment shortcut that calls `mymind-client ptt`.*
- **Other ways to trigger push-to-talk:** the running client accepts `mymind-client toggle` (and `start`/`stop`) over a local socket protected by a per-user secret, for Linux desktop shortcuts, macOS Shortcuts or a Stream Deck.
- **Linux tray support varies.** GNOME needs the AppIndicator extension; KDE and most others work.
- **The phone web app needs HTTPS for mic access.** Browsers allow the microphone only on secure origins. Options: install a local certificate authority on the phone (`mkcert`), or Tailscale's HTTPS certificates (needs internet once, to issue them). The tray clients avoid this because they aren't browsers.
- **LAN security.** Voice and memories travel over the home network, so the server only accepts paired devices (a one-time code shown on the server), and all traffic is encrypted with TLS. Clients pin the server's certificate at pairing time.
- **Small-model parsing reliability.** Mitigation: phrase files first, schema-constrained output, a short menu of
  intents that can apply right now, and confirmation before acting on a model's guess at a change (§8.1).
- **SQLite extension loading** on the server's Python (see §13).
- **Whisper making up text from silence or very short clips.** Mitigation: skip clips under about 0.3 s, use voice activity detection to trim, and drop known filler outputs.
- **Away from home and offline, recall isn't available** (capture still works, §12). Accepted for the MVP; a read-only local copy of the vault on a laptop is a possible later feature.
- **Queued clips on clients** are the only recordings that touch disk by default, and only until they're uploaded and transcribed. They live in the client's own settings folder.
- **Card granularity:** one capture may hold several ideas. MVP: one capture becomes one card, and splitting is a later feature.
