# MyMind

A voice-first, local-only personal memory: a wiki for your brain, reached with push-to-talk.

Tell it things as they happen ("Remember that Sam recommended the book Piranesi") and ask about them later ("The
other day I watched a movie with Annabel. What was it?"). Every memory is a plain markdown note you own, linked
to the people, places and projects in it, and readable in any editor, Obsidian included.

- **Local-only.** Everything runs on your own computers. Once the models are downloaded, no internet is needed.
- **Push-to-talk only.** Nothing is ever "always listening": a keyboard shortcut opens the mic, and it closes again.
- **No recordings kept.** Speech becomes a transcript you can correct; the audio is discarded.
- **One server, many clients.** One always-on computer holds your notes and runs the models. Each device,
  the server included, talks to it through a small menu-bar (tray) app.

**Status:** early development. Remembering, asking, linking and correcting by voice, the web UI, and running in the
background all work, as do install scripts; double-click installers may follow.
See the [changelog](CHANGELOG.md) and the [design](docs/MVP-DESIGN.md).

## Requirements

- [uv](https://docs.astral.sh/uv/) on every machine, which brings its own Python (the install script below installs
  it if need be).
- **Server:** a computer that stays on, ideally with 16 GB of memory or more. MyMind then uses the
  language model `gemma4:e4b`, which takes about 12 GB. With less memory it uses a smaller one, `bonsai-2:9b`, which is
  slower and answers less well. If the computer also runs other big programs, choose the smaller one in **Settings**.
  - [Ollama](https://ollama.com) (or any OpenAI-compatible model server), installed separately. Without it, MyMind
    still runs, but only understands set phrases such as "remember…" and searches by keyword only.
  - Speech output is made on the server, so it depends on the server's system, not the clients': on a macOS
    server, the built-in voices (nothing to install). On a Windows or Linux server,
    [Piper](https://github.com/rhasspy/piper), a local neural voice engine, with one voice you download (see below).
- **Clients:** macOS or Windows (Linux works where the desktop has a tray), with a microphone and speaker.

## Install

Get this folder onto each computer (download it, or `git clone` it), then, in a terminal inside it, on macOS or
Linux:

```bash
sh setup.sh
```

On Windows:

```bat
setup.bat
```

It installs uv if need be, then MyMind with the speech package that suits the computer (MLX on Apple Silicon,
whisper.cpp on an Intel Mac, faster-whisper and Piper on Windows and Linux), then runs `mymind setup`, described
just below. For a device that only uses push-to-talk with a server elsewhere, add `client` (`sh setup.sh client`,
`setup.bat client`). Afterwards `mymind` and `mymind-client` work in any new terminal.

To update, `mymind update`: it installs MyMind again from where it came from (for a folder, `git pull` there
first), then restarts the server and push-to-talk. `--from` installs from somewhere else instead, such as the
repository's `dev` branch: `mymind update --from https://github.com/haxys/MyMind@dev`. `mymind restart` only
restarts them. Your settings and notes are kept either way.

To remove MyMind, `mymind uninstall`: it stops the server and push-to-talk, takes away their starts and the
launcher, and uninstalls the program. It asks whether to delete the settings, search index and paired devices
too. Your notes are never deleted: the folder is yours to keep or delete. Ollama and its models are left, as are
uv and its Python (`uv tool list`; uv's own documentation says how to remove it).

The rest of this section and the next are for running MyMind from the source folder instead (`uv run …`), as when
developing it.

## Server setup

On macOS (add `--extra client` to use push-to-talk on the server's computer too):

```bash
uv sync --extra server --extra stt-mlx         # Apple Silicon
uv sync --extra server --extra stt-whispercpp  # Intel
```

On Windows or Linux:

```bash
uv sync --extra server --extra stt-faster --extra tts-piper
```

Then:

```bash
uv run mymind setup
```

`setup` asks how you'll use MyMind (just this computer, shared with other devices at home, or as a server only)
and where to keep your notes (`~/MyMindVault` by default). It creates the config (`~/.mymind/config.toml`), the
notes folder and the server's certificate; uses the speech package you installed; offers to download the language
and embedding models if Ollama is there (4 to 10 GB, once); and starts the server, and push-to-talk on this computer,
now and at every login. A server only, or one set up over SSH, starts when the computer starts instead, with no
one logged in; that asks for an administrator's password once (on macOS it's a LaunchDaemon that runs as you; on
Linux, your systemd user service with lingering on). Run it again at any time: it keeps your settings and changes
only what you choose differently. `--yes` takes every default.

By hand instead: `uv run mymind init` (config, notes folder and certificate), `ollama pull` for the
`[llm]` and `[embedding]` models named in the config, then `uv run mymind serve` (or `uv run mymind service install` to
start it at login, `--at-boot` to start it with the computer).

- The first transcription downloads the Whisper speech model (`small.en`, about 500 MB). On Apple Silicon,
  whisper.cpp (`--extra stt-whispercpp`) works too; set `[stt] backend` in the config to switch.
- **Parakeet** is another speech engine to try on Apple Silicon (`--extra stt-parakeet`, or
  `MYMIND_EXTRAS=stt-parakeet sh setup.sh` for the installed copy; then `[stt] backend = "parakeet"`). It downloads
  2.5 GB, takes about 1.3 GB of memory where `small.en` takes about 0.5 GB, and works out which European language it
  hears by itself. `mymind bench-hearing` compares engines on your own voice
  (see [Testing](docs/testing.md#comparing-speech-engines)).
- **Voice on a macOS server:** `[tts] backend = "say"` uses the system voices. To pick one, set `[tts] voice` to its name, such
  as `"Samantha"`; `say -v '?'` lists those installed, and more (including higher-quality "Premium" ones) are in
  System Settings > Accessibility > Spoken Content > System Voice > Manage Voices.
- **Voice on a Windows or Linux server (Piper):** download a voice from the
  [Piper voice list](https://huggingface.co/rhasspy/piper-voices/tree/main), for example `en/en_US/amy/medium`:
  both its `.onnx` file and the `.onnx.json` beside it, into the same folder. Then set `[tts] voice` to the full path
  of the `.onnx` file (a path, not a name). Piper also works on macOS if you prefer its voices:
  `--extra tts-piper` and `[tts] backend = "piper"`.
- To use a different language model, type its name in the web UI's **Settings** and press Save: one from
  [Ollama's library](https://ollama.com/library), such as `gemma4:e4b`, or a Hugging Face path, such as
  `unsloth/gemma-4-E4B-it-GGUF` (add `:Q8_0` or the like for one version; the page's address works too). Ollama downloads
  it if it isn't there, and MyMind switches once it has answered a test. From Hugging Face, only models in GGUF format
  work, in a single file. An embedding model works the same way. Or set `[llm] model` in the config and run
  `mymind setup`. `mymind bench-parser` compares models on your machine
  (see [Testing](docs/testing.md#choosing-a-language-model)).
- `[llm] answer_temperature` (default 0.5) sets how freely answers to your questions are worded; 0 gives the same
  words every time. Understanding what you say always uses 0.
- **Other languages:** `[stt] language` is the server's language, and each paired device can have its own (the web
  UI's **Devices** tab). Another language needs a Whisper model without `.en` (`small`, `medium`), a voice for it
  (`[tts] voices = { de = "Anna" }`: a macOS voice name or a Piper `.onnx` path), and for searching by meaning, a
  multilingual embedding model such as `bge-m3`. The language model understands what you say in any language; the
  common English phrasings are also recognised without it (`nlu/phrases/en.yaml`). MyMind answers in English until
  there's a reply file for the language: `mymind translate-replies de` drafts one with the language model into
  `replies/` in the state folder, for someone who speaks German to check before restarting the server.

## Client setup

On each device, the server included:

```bash
uv sync --extra client
```

Start the client:

```bash
uv run mymind-client run
```

The tray icon appears at once, and push-to-talk already works: what you say is kept until it's connected. The
first time, a setup page opens in your browser:

- **Just this computer:** MyMind on one machine. It uses the server on this computer if there is one (it finds it
  by itself, no code needed), or sets one up that only this computer can reach, started now and at every login.
  This needs the server installed too: `uv sync --extra server --extra client`.
- **Look for servers on my network:** lists the MyMind servers at home; choose yours, then pair with a code as
  below. (A server set to listen on this computer only doesn't show up, nor one with `[discovery] announce =
  false`.) `mymind-client discover` lists them in a terminal.
- **Enter a server's address:** a server on another computer. Get a one-time code there, with `mymind pair` or
  under **Devices** in the web UI. On the page, enter the server's name (`my-server.local`; the port is 8443
  unless you changed it), check that the fingerprint matches the one beside the code, then enter the code.

A client on the server's computer also pairs by itself in the background, page or not. If the server's address
changes later (home routers hand them out), a paired client finds it again by its certificate. To move to another server
later, choose **Pair with a server…** from the tray menu. In a terminal, `mymind-client pair` (this computer) or
`mymind-client pair <server> <code>` does the same.

- macOS asks for **Microphone** and **Accessibility** permission. The shortcut can't work without Accessibility;
  until it's allowed, setup and the tray menu ("The shortcut needs your permission") say which program to switch
  on, and the shortcut works as soon as you do. `mymind-client shortcut` checks it.
- Settings (shortcut, tap or hold mode, timeout, microphone) are in `client.toml`; `mymind-client --help` shows where.

## Backups

The vault's version history protects you from mistakes, not from losing the drive. Give MyMind a folder on another
drive or a NAS, in the web UI's **Settings** or in `config.toml`:

```toml
[backup]
dir = "/Volumes/Backup/MyMind"
```

The folder must already exist (MyMind never creates it, so an unplugged drive can't end up as a folder on this
disk). While the server runs, it copies the vault's history there daily, whenever the folder is there, plus the
server's settings. `mymind backup` backs up now; `mymind backup --status` says when the last one was. On macOS, a
Time Machine backup that includes the vault counts too.

If the last backup is more than a week old (`warn_after_days`), or there's none, the web UI and the client's tray
menu say so. To restore, clone the copy (any git tool works) and point `vault` at it:

```bash
git clone /Volumes/Backup/MyMind/vault.git ~/MyMindVault
```

## Starting at login

Once it works from the terminal, let the server and the client start by themselves when you log in, with no
terminal open:

```bash
uv run mymind service install
```

```bash
uv run mymind-client service install
```

Each starts right away too, and says where its log is (`server.log` in the state folder, `client.log` beside
`client.toml`). `service status` and `service uninstall` check or undo it. This uses the system's own mechanism,
with no admin rights: a LaunchAgent on macOS, a systemd user service for the server and a desktop autostart entry
for the client on Linux, and the Run key on Windows. On macOS and Linux a crashed server or client is restarted;
quitting the client from its menu keeps it quit until the next login.

To start the client again after quitting it, open **MyMind** with your other apps: `mymind setup` puts it there
(`~/Applications` on macOS, the Start menu on Windows, the app menu on Linux), or `mymind-client launcher
install`. Opening it while the client runs does nothing, so there's never a second tray icon.

- It runs the copy of MyMind you installed it from: don't move or delete that folder, or run `service install`
  again after you do.
- **macOS:** started this way, the client asks for its permissions as Python, not as your terminal. Setup and the
  tray menu say which program to switch on under Accessibility; after a Python update, they ask again.
- It starts at **login**, not at boot. For a server that should come back after a power cut, turn on automatic
  login for its account; on Linux, `loginctl enable-linger` starts the server at boot without one.

## Using it

Press **⌘ Shift Space** (macOS) or **Ctrl Shift Space** (Windows, Linux), speak, and press it again. The mic also
closes by itself after 60 seconds. A chirp marks each start and stop, and the reply is spoken.

- **Remember:** "Remember that…", or just tell it something. It saves a note with a title, the date it happened
  ("the other day" and "last Tuesday" are worked out for you) and the people, places and named events in it. If a name
  is new or sounds like one it knows, it asks first ("Did you mean Annabel?"); answer yes or no, in any words ("Yes,
  please", "fo sho"). A first name alone means the person with a page who has it; if several do, it asks which, every
  time.
  While a question waits, the tray icon is blue with a "?", and your next push-to-talk is the answer.
- **About you:** tell it about yourself ("I'm allergic to cats", "my name is…") and the note is linked to your
  **About Me** page, made the first time (a person page marked `me: true`). The web UI's **About me** opens it to
  edit; give it your name as its title, and answers will know which name in your notes is you.
- **Ask:** "What movie did I watch with Annabel the other day?" It finds the notes that fit (names and times in the
  question narrow the search), and the language model answers from them alone ("Arrival, on Thursday the 17th.").
  MyMind is your memory, so it answers as you: "What do I think about Annabel?" gets "I think she's wonderful." if
  your notes say so. If nothing fits, or the notes found don't hold the answer, it says so rather than guess or make
  up an opinion. If a note comes close, it reads you that one and says it isn't sure. An answer from one day's notes
  says which day ("That's from March 3rd."). For a minute after a question you can follow it up ("And who was with
  me?"), on the same device; what you asked is kept in memory only, never saved. Ask how many
  times or when last, and it goes through the likely notes one by one and adds them up ("I count 14, the latest from
  December 14th."); what has to be counted takes longer, so it says "Let me count." first. Without the model, it
  reads you the best note in your own words, and doesn't understand follow-ups. `mymind ask "…"` (and the
  client's log) also lists the cards it chose from, best first, each with its similarity to the question, so you can
  judge the matches yourself.
- **Keep promises:** "I told Theo I'd lend him the tent on Friday" is saved as something to do, with who it's for and
  when it's due. "What have I said I'd do?" reads out what is still open, soonest first, three at a time. When you say
  you did one ("I lent Theo the tent"), it asks whether to mark it done; "undo" opens it again. An answer about Theo
  may end with the first thing you still have to do for them, once a day. In the note's header, `done:` is empty until
  it's done and then holds the day, so you can also fill it in by hand. A task without a `done:` line, such as one saved
  before tasks were tracked, is never read out as still to do: after the open ones, it offers to go through these one
  by one, and marks each as you answer yes or no ("skip" leaves one, "stop" ends it). Without the model, only "Remember to…" makes a task, and tasks
  can't be listed or closed by voice.
- **Link:** "That reminds me of…" saves a new card and offers to link it to the one you just heard about ("Link it to
  Rafael's paella as 'reminded me'?").
- **Delete:** "Delete Rafael's paella" or "delete the page for Annabel" finds it by name. It always asks first, and
  for a page says how many cards mention it (they keep the name; the link just leads nowhere). "Undo" brings it
  back.
- **Browse, link and edit in the web UI:** voice keeps to what needs no hidden context, so opening pages, following
  links, linking cards, renaming and fixing words are done in the web UI, where you can see what you're changing.
  Change a page's title and every link to it follows, still showing the words it did.
  Fixing a transcript by hand there (or in Obsidian) also updates the summary, unless you've edited the summary
  yourself; then the web UI asks before rewriting it.
- **When the server is away** (asleep, off, or you're out with a laptop): push-to-talk still records. A chirp and a
  grey icon say the capture was saved; it's sent when the server is back, with the time you spoke it, and the clip
  is then deleted. Questions can't be answered until then.
- **Undo:** "That's wrong" takes back what was just added, and removes nothing if you last asked a question, so a wrong
  answer never costs you a note. "Undo" takes back your device's latest change (a card, a link, a name fix, a new
  page), one step at a time. If that change is more than five minutes old, it first says what it would undo and
  waits for a yes. It won't overwrite an edit made since; the web UI's history can still restore any version.
- **Be interviewed:** "Ask me something" (or "interview me") starts questions about the sparse parts of your notes:
  the ones with little written and few links, those you mention most first. The language model writes each question
  from the note, and follow-ups from what you answer. Questions are open, and one that suggests something you never
  said is written again, as a question can plant a memory (without a model, fixed questions ask how you met someone, the
  story behind a place, or when something happened). Each answer is added to the card it's about, in your own words
  under the question (`## Interview`), and the next question follows (up to two more on the same subject, then
  another). A subject you've been asked about rests for a month. Something else said in between is handled as usual, and the question
  stays open. "Skip" or "next" moves on and leaves that subject alone for a month; "stop", "that's enough" or "not
  now" ends it, as does two minutes without a reply. "Undo" (or "that wasn't an answer") takes back the last answer
  and asks its question again. MyMind never starts an interview by itself. Answers from before 0.6 are cards of
  their own: `mymind merge-answers`, on the server, shows which card each would move to, `--apply` moves them, and
  `--undo` takes that back.
- **Hear it again:** "Take me back to Lisbon" (or to someone, a month, "the wedding") reads up to five of your notes, one at
  a time, in the words you said them in, oldest first, each with the day you said it. "Next" goes on, "stop" ends it, as
  does two minutes without a word. "What did I think of it at the time?" does the same for what you last asked about,
  with the notes that say what you thought first in line. Nothing is summed up, and your to-dos are left out.
- **"Don't bring this up":** replays and interviews then leave that note alone, while a question still finds it. "This" is
  the note you just heard, or what an interview is asking about; or name it ("don't bring up the quarrel"). For
  a person's or place's page, the notes about them are left alone too. "Undo" takes it back, and the web UI's **Bring up
  again** does at any time (it's `bring_up: false` at the top of the note).
- **Notes on people and places:** what you write on a person's or place's page ("We got together in June 2015") is
  found like any card when you ask about them.
- **Web UI:** open `https://<server>:8443/` in a browser. The certificate is the server's own, so the browser warns
  once; check that the fingerprint matches the one `mymind serve` prints, then accept it. Pair the browser with a
  code from `mymind pair` (or from **Devices** in a browser that's already paired). Then ask and remember by typing,
  see the notes each answer came from with their similarity, browse and search notes, read them with their links
  and the notes that link to them, edit or delete them (with an Undo), see each note's
  history and restore any version, pair or unpair devices, and change models, voice and the similarity cutoff
  without restarting (a new model is tried first; if it doesn't load or answer, nothing changes).
- **Type instead of speaking:** `mymind say "remember that the spare key is under the blue pot"` (or
  `mymind-client say`), on any computer paired with the server, the server's own included. It's the same
  conversation as push-to-talk on that computer, so `mymind say yes` answers a question it asked.
- **Ask from a terminal:** `mymind ask "…"` answers a question, lists the notes it chose from and how it answered,
  and never saves anything. On the server's computer it reads the vault there; anywhere else it asks the paired
  server. `--local` or `--remote` chooses for it.
- **Other triggers:** `mymind-client toggle` starts or stops listening, for desktop shortcuts on Linux (Wayland blocks
  global shortcuts), macOS Shortcuts or a Stream Deck.
- **Not hearing you?** `mymind-client mic-test` says whether the mic sends silence (a mute key or privacy setting),
  is too quiet, or works; `mymind-client devices` lists microphones.
- **On the server:** `mymind ask "…"` also shows which search found each note, `mymind find` searches
  by keyword and filters, `mymind history` shows every change (the notes folder is a
  git repository), and `mymind devices` lists paired devices.

## More

- [Design](docs/MVP-DESIGN.md): how it works and why, and the milestone plan.
- [Changelog](CHANGELOG.md): what has changed.
- [Testing](docs/testing.md): checks on real hardware, the release walkthrough, and the benchmarks.
- [Contributing](CLAUDE.md): principles, quality checks, development setup.

## License

[MIT](LICENSE)
