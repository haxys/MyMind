# Changelog

Notable changes, newest first. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **"Take me back to Lisbon":** hear up to five notes about a place, a person, a time or anything else, one at a time, in
  the words you said them in. "Next" goes on and "stop" ends it. "What did I think of it at the time?" reads the notes
  from then instead of giving an answer.
- **"Don't bring this up":** replays and interviews leave a note alone, and a question still finds it. For a person or a
  place, the notes about them are left alone too. The web page has a button for it on every note.
- **Promises and things to do:** "I told Theo I'd lend him the tent on Friday" is saved as a task, open until it's done.
  "What have I said I'd do?" reads out the open ones, soonest first. Saying you did one offers to mark it done, and an
  answer about someone may end with the first thing you still have to do for them (never one you don't want brought
  up). A task's note has two new fields,
  `due` and `done`; an empty `done:` means it's still to do. Tasks you already have don't say whether they were done, so
  they're never read out as open; after your open ones, MyMind offers to go through them with you, and marks each only
  as you answer.
- A harder test of answers: a simulated year of 455 notes and 91 questions about it, on how many times, when last, what
  was promised and what has changed since. `mymind seed-test-vault <folder> --year` writes it, and
  `mymind eval --vault <folder> --year --answers` asks it.
- **Follow-up questions:** for a minute after a question, the next one can lean on it: "When did I climb at the quarry?",
  then "And who was with me?". What you asked is kept in memory only, never saved. A question asked within that minute
  takes a little longer.
- **Counting:** "How many times did I go climbing with Theo this year?" and "When did I last see Priya?" are answered by
  asking the language model about each likely note by itself, then adding up: "I count 14, the latest from
  December 14th." That can take a while, so by voice you hear "Let me count." first. If the model stops answering, it
  says it couldn't count rather than give a number that may be short, and if time runs out, it says "at least".
- An answer from one day's notes says which day: "That's from March 3rd."
- **Use a model from Hugging Face** by typing its path, such as `unsloth/gemma-4-E4B-it-GGUF`, as the model in the web
  page's settings. Any model Ollama doesn't have yet, from there or its own library, is now downloaded when you save,
  with progress and a Cancel button. MyMind switches once it has answered a test, and says how much memory it takes.
  `mymind setup` takes the same paths from the config.
- **Compare speech engines on your own voice:** `mymind bench-hearing` makes sentences from the names in your notes,
  `mymind-client record-sentences` records you reading them, and the first then shows how many words and names each
  engine got right. The recordings are yours to keep or delete; nothing you say to MyMind is saved this way.
- **Parakeet v3** as another speech engine on Apple Silicon (`stt-parakeet`). It isn't the default.

### Changed
- Speech recognition is told the names you use most and most recently, not the first 60 it finds in your notes.
- When the language model finds no answer, the closest note is read out, flagged as unsure, whenever it's close enough in
  meaning. Before, that took both searches ranking the same note first. It's never done for what you think or feel.
- A new language model must answer in the form MyMind asks for, not just answer, before it's used. If a model can't be
  used, the model server's own reason is shown.
- **New default models:** a new install uses `gemma4:e4b` on a computer with 16 GB of memory or more, and `bonsai-2:9b`
  with less, instead of `llama3.2:3b`. The default `[embedding] min_similarity` is 0.55, not 0.6. An install you already
  have keeps what its config says.
- **MyMind answers as you:** it's your memory, so "What do I think about Annabel?" (or "What do you think…?") is
  answered "I think she's wonderful.", not "You think…", and only if your notes say so. Without the language model,
  your note is read as you wrote it ("My wife is Ana."). Interviews and yes-or-no questions still say "you".
- **Interview questions don't suggest things:** one that mentions something you never said, or that yes or no would
  answer, is written again.
- After updating, every note is indexed again once, which can take a few minutes.
- A reply file for another language needs new entries, or replies are in English: `not_all_read`, `from_day`,
  `nothing_removed`, `counted`, `counted_at_least`, `last_time`, `let_me_count`, `couldnt_count`, `change_done`,
  `change_to_do`, `change_quiet`, `change_bring_up` and those under "things to do", "don't bring this up" and "taking
  you back"; see `replies/en.yaml`. Its answers are in the old voice ("Your notes don't say.") until you edit
  `not_in_notes`. Its `second_person` list is no longer used.
- `mymind eval --answers` also checks for opinions your notes don't give, and lists answers that say "you". Questions
  that several notes answer are scored too, as `several`: right only if nothing is left out, or listed that doesn't belong.
- `mymind eval --answers` scores each kind of question by itself, counts included, and counts guesses, misses and made-up
  answers apart. Repeat `--model` and `--min-similarity` to compare them in one run. It now uses the `--min-similarity`
  you give, which it ignored.
- **Every note close enough to a question is found and read**, not only the best five, and an answer can be longer. The
  only limit is what the language model can read at once; if some notes don't fit, the answer says so. With a larger
  context on the model server (Ollama: `OLLAMA_CONTEXT_LENGTH`), raise `context_tokens` under `[llm]` to match.
- A note found only by its meaning must be nearly as close to the question as the best one. `mymind eval --sweep` shows how
  much each cutoff finds and lets through.
- When two notes disagree because something changed, the answer comes from the later one.
- The language model gets 30 seconds to answer instead of 10, unless you set `timeout_s` under `[llm]`: one that has to
  load first was given up on.
- `mymind update` no longer shows uv's "Nothing to upgrade", which came right after MyMind was reinstalled.

### Fixed
- **"That's not right" after an answer removed the last note you had saved**, though it had nothing to do with the answer.
  It now takes back only what was just added, and otherwise removes nothing and says so. "Undo" still takes back the
  last thing you added, whatever was said since.
- When the language model doesn't answer, MyMind says so before reading the closest note, instead of passing it off as
  the answer. The log tells a model that was too slow from one that can't be reached.
- "What do I think about…?" and "How do I feel about…?" someone or somewhere found nothing unless a note used those
  words. Their page and the notes about them are now read.
- **Answers use every note that fits:** a question with several answers got only the first, or "My notes don't say."
- "List every…", "Show me all…" and the like searched for those words too, which hid notes that fit and could put
  someone's page first. A note a little under the similarity cutoff is now found beside one that is over it.
- A reply from a model that trails off into blank lines, as Gemma 4 can on Ollama, is cut short and read, instead of
  being given up on after many seconds.
- An answer that is only a number ("9025", "3:41", "$240") is given, instead of being rejected.
- The language model could answer with a name from its own instructions. They no longer hold made-up names or facts.
- A place mentioned in passing ("the garage behind the office") no longer hides the notes that aren't about any
  place.
- More times are understood in English questions: "three weeks ago", "two months ago", "last summer" (seasons are the
  northern hemisphere's), "since June", "between May and July", "in March 2024".
- A note read out keeps the days it names, said as dates: "The appointment is December 25th", not "The appointment
  is." A time like "last month" is kept, with the day you said it first.

## [0.7.1] - 2026-12-22

### Fixed
- **Faster spoken replies on macOS:** a server started at login or at boot ran at low priority, which added seconds
  before each reply. `mymind update` fixes a server that's already set up. If `mymind setup` also set Ollama to start
  at boot, it keeps the low priority until you run
  `sudo plutil -replace ProcessType -string Interactive /Library/LaunchDaemons/net.mymind.ollama.plist` and restart
  the computer.

## [0.7.0] - 2026-12-21

### Changed
- **Edit a page while MyMind changes it:** if an interview answer (or anything else) is added to a page you have open
  in the web UI, saving keeps both. Only when both change the same part is the save refused.
- An interview says "Tell me something about Oregon." when it has no better question, and in place of "What does Oregon
  mean to you?".
- **Shorter titles:** a new note whose title comes back as long as the note is given a shorter one ("Cat naps on my
  keyboard").
- Saving is faster in a big vault: the history entry looks only at the files that changed.

### Fixed
- Interviews fell back to "What would you like to remember about…?" too often: good questions were turned down as not
  being about their subject, even when the model had just named that subject.
- The model is no longer told it may have nothing to ask when an interview opens a subject. When it writes no usable
  question and the plain one is asked instead, the server's log says why.
- On Apple Silicon (MLX), a `.en` speech model now loads the English model, as set, rather than the multilingual one
  of the same size. It's downloaded the first time you speak after updating (`small.en`: about 500 MB).
- When a yes or no is misheard, the question stays open and is asked again, instead of being dropped.
- A few words MyMind doesn't understand are said back ('I heard "Now"'), so you can tell when you were misheard.
- Commands ("undo", "yes", "no") are recognised with stray punctuation around them, and when the language setting is
  blank or has a region (`en-US`).
- "Undo" says what it takes back in plain words ("Undone: renaming Alice to Alice Reyes"), in your language.
- Undoing a change no longer takes back an edit made in another editor just before it.
- Two changes to one note at the same moment can no longer overwrite each other.

## [0.6.0] - 2026-12-21

### Changed
- A page's history in the web UI shows the latest 3 edits, with a button for the rest.
- **A first name is enough:** "Alice" links to the page for Alice Reyes if she's the only Alice. If there are more,
  MyMind asks which ("Did you mean Alice Reyes?"), every time. A question with a full name is no longer also about
  others who share the first name.
- **Interview answers go on the card they're about** instead of becoming new cards: the question and your own words
  are added under `## Interview`, and "undo" takes them back off.
- **Interview questions know what you've already said:** the model reads what linked notes say, not only their
  titles, and a question already answered isn't asked again. Each question is about its own subject, not about
  someone or something linked to it.

### Added
- **Renaming a page keeps its links:** change a page's title and every link to it follows, still reading as it did
  (`[[Alice]]` becomes `[[Alice Reyes|Alice]]`; the people, places and topics listed at the top of a card just get
  the new name). The page's file is renamed to match, its history goes with it, and one "undo" takes it all back. A
  title another page already has is refused. A page whose file doesn't match its title (an About Me page still in
  `Me.md`) is put right the next time you save it.
- **Named events** ("Burning Man") are listed on the card under topics, and offered a page like people and places.
- **`mymind merge-answers`** moves earlier interview answers onto the cards they're about. It shows what it would do;
  `--apply` does it, and `--undo` takes it back.

### Fixed
- The words shown for a link under `## Links` (`[[Alice Reyes|Alice]]`) are kept when MyMind changes a card.
- **The model always knows who you are:** every request to it gives your name, from your About Me page.
- **"Who am I?" is answered:** the model always reads your About Me page with a question, whatever the search found.
- **Everything on a card is searched and read:** text under headings of your own was left out of search and answers.
  The index is rebuilt once, by itself, when the server starts.
- The model is told what counts as a name, so "I" or "the TV" is less often taken for a new person or place.
- Interviews no longer ask about the answers you just gave.
- Lines under `## Links` that aren't links to notes are kept when MyMind changes a card.

## [0.5.0] - 2026-12-21

### Added
- **`mymind ask` and `mymind say` work on every computer:** on a client, `mymind ask "…"` now asks the server it's
  paired with instead of an empty vault on that computer; on the server's computer it reads the vault there, as
  before (`--local` and `--remote` choose for it). Nothing asked is ever saved. `mymind say "…"` types to the server
  like `mymind-client say`, pairing the server's own computer with it first if needed.
- **`/api/ask`:** answers a question from the vault and never saves what was asked.

### Fixed
- `mymind-client say` says when the server can't be reached, instead of a traceback.

## [0.4.0] - 2026-12-21

### Changed
- **The model writes interview questions:** "Ask me something" now asks about the notes with the least written and
  the fewest links, the most mentioned first, with a question the model writes from the note; follow-ups build on
  your answer, and the model stops when there's nothing more to ask. Without a model, the fixed questions remain.
  A subject asked about rests for a month.

### Added
- **`mymind bench-questions`** shows the first interview questions the model would ask from your vault, and how
  long each takes.

## [0.3.0] - 2026-12-21

### Changed
- **Answers are worded more freely:** the model answers questions at `[llm] answer_temperature` (default 0.5), so
  the same question isn't always answered in the same words. Understanding what you say stays strict (0).

### Fixed
- **Spoken answers no longer include `[[wikilinks]]`:** a linked name is said as its words (`[[Page|shown]]` as
  "shown"), so text-to-speech no longer drops it.

## [0.2.0] - 2026-12-21

### Added
- **`mymind translate-replies <language>`** drafts MyMind's replies in another language with the local model, for
  someone who speaks it to check; your reply files live in `replies/` in the state folder.
- **Voices and dates per language:** `[tts] voices` gives each language its own voice; a time phrase in another
  language ("vorgestern") dates a memory; titles, tags and answers from the model follow the language spoken.
- **Delete a card or page** by name ("delete Rafael's paella", "delete the page for Annabel"), after a yes; "undo"
  brings it back. The web UI has a Delete button, with an Undo. A deleted page's name stays on the cards that
  mention it.
- **Replies in your language:** everything MyMind says now comes from a reply file per language
  (`replies/en.yaml`; English ships), with dates, plurals and lists said the language's way. A device set to a
  language with a reply file is answered in it; a broken or incomplete file is refused and English is used.
- **A language per device:** the Devices tab gives each paired device the language it speaks (blank: the server's
  `stt.language`). Speech is recognised, and phrases matched, in that language. Whisper's `.en` models only hear
  English, so settings refuse another language with one.
- **Commands in your own words, from a short menu:** when no phrase matches, the model chooses from the few
  commands that need no hidden context: remember, ask, undo, delete by name, "ask me something", and, while a
  question waits, yes or no in any words ("fo sho"). An undo the model reads into unusual words is asked about
  first. The English phrases live in a data file (`nlu/phrases/en.yaml`), the first step to other languages.
- **About Me:** tell MyMind about yourself ("I'm allergic to cats", "my name is…") and the note is linked to your
  About Me page (a person page marked `me: true`, made the first time); the web UI's **About me** opens it. Its
  title is the name answers take to be you, so a note about someone else isn't read back as about you.
- **"Ask me something":** an interview that fills gaps in your notes (how you met someone you mention often, the
  story behind a place, when something happened). Answers become new linked cards with their question; "skip"
  and "stop" steer it, "undo" takes back an answer and asks again, and it ends quietly after `[interview] wait_s` (2 minutes) without a
  reply. Answered questions aren't asked again; skipped subjects rest for a month. `mymind bench-parser` scores
  how well a model tells answers from other things.
- **`mymind uninstall`** stops MyMind, removes its starts at login or boot and its launcher, and uninstalls it;
  settings go only if you say so, and notes never.
- **`mymind update`** installs MyMind again from where it came from (or `--from` a folder or git URL) and restarts
  the server and push-to-talk on this computer; `mymind restart` only restarts them. `mymind-client quit` quits
  the tray.
- **Install scripts:** `sh setup.sh` (macOS, Linux) or `setup.bat` (Windows) installs uv if need be, then MyMind
  with the speech package that suits the computer, and runs `mymind setup`; `client` installs push-to-talk only.
  Run again, setup moves the login and boot starts to the newly installed copy, and starts a server that had
  stopped.
- **MyMind is with your other apps:** setup adds it, with its icon, to Applications on macOS (`~/Applications`), the
  Start menu on Windows and the app menu on Linux, so a quit tray can be started again without a terminal
  (`mymind-client launcher install|uninstall`). Opening it while the tray runs doesn't start a second one.
- **`mymind setup`:** one command sets MyMind up on a computer, asking how it will be used (just this computer,
  shared with other devices, server only, or client only) and where your notes go. It uses the speech package
  installed, offers to download the models, starts everything at login and pairs push-to-talk on this computer.
  Safe to run again. Over SSH it suggests a server only, as there's no screen there for push-to-talk.
- A server can start when the computer starts, with no one logged in (`mymind setup` does this for a server only or
  over SSH; `mymind service install --at-boot`). It asks for an administrator's password once.
- Setup also makes sure a server that starts at boot has its models then: if Ollama only starts at login, or not at
  all, it's set to start at boot too (on macOS; Linux's Ollama installer already does), and Ollama started by
  another tool at login is pointed out. An Ollama that already starts at boot on another port is offered, so
  MyMind uses it rather than a second one. For other devices, setup shows the server's `.local` address and its IP.
- A speech backend that isn't installed says, in the server log and status, the command that installs it.
- **The tray shows when MyMind is waiting for your yes or no:** the icon is blue with a "?" until you answer with
  your next push-to-talk.
- **Server discovery:** servers announce themselves on the home network (mDNS; never when listening on this
  computer only; `[discovery] announce`). The setup page's **Look for servers on my network** lists them, and
  `mymind-client discover` does in a terminal. A paired client whose server changed address finds it again by its
  certificate.
- **Smooth first start:** an unpaired client starts at once (captures are kept until it's connected) and opens a
  setup page: **Just this computer** pairs with the server here with no code, or sets one up (this computer only,
  started at login); **Enter a server's address** pairs with another computer. A
  client on the server's computer also pairs by itself in the background. `mymind-client pair` with no arguments
  pairs with this computer.
- **Backups:** set `[backup] dir` (or Settings in the web UI) to a folder on another drive and the server mirrors
  the vault's history there daily, with its settings; `git clone` restores it. `mymind backup` backs up now. The
  web UI and the tray warn when the last backup (MyMind's, or Time Machine's on macOS) is over a week old.
- **Reconnects by itself:** the client checks the server every 30 s, shows when it's unreachable without waiting
  for you to talk, and retries (2 s, doubling to a minute). Captures saved meanwhile are sent when it's back, oldest
  first with the time you spoke them, without a spoken reply, and each clip is deleted once the server has it. A
  device unpaired on the server says so in the tray instead of retrying.
- **Pairing in the browser:** the setup page is served by the client on this computer only: type the server's
  name, compare fingerprints, enter the code. The tray menu's **Pair with a server…**
  switches servers without a restart. The web UI shows the server's fingerprint beside each new code, and
  `mymind-client pair` accepts a bare server name. An unpaired client can be set to start at login.
- **Start at login:** `mymind service install` and `mymind-client service install` start the server and the
  client when you log in, in the background, logging to a file (`status` and `uninstall` too). macOS LaunchAgent,
  Linux systemd user service or desktop autostart, Windows Run key; no admin rights. `serve` and `run` take
  `--log FILE`.
- Default language model: `llama3.2:3b`. Understanding what you say takes about 1.3 s, where `llama3.1:8b` took
  about 2 s; the 8B model can answer questions more in its own words, so set it in `[llm] model` if speed matters
  less.
- Answers may work out what plainly follows from a note (a middle name from a full name).
- Answers draw on different notes: a near-copy of a note already read adds its date ("the same again: …") instead
  of crowding out other notes.
- **Link by voice:** "that reminds me of…" saves a card and offers to link it to the one just talked about.
  Browsing, other links and corrections are done in the web UI.
- A card's summary follows its transcript: correct the transcript anywhere (web UI, Obsidian) and a summary you
  haven't touched is remade. One you have edited is kept, and the web UI offers to rewrite it.
- **Undo** (or "that's wrong") takes back your device's latest change, one step at a time, unless the note was
  edited since. A change more than five minutes old is named and asked about first.
- Text on person and place pages is searched and embedded like any note. Cards still come first when a page only
  shares a word with the question.
- **Web UI** at `https://<server>:8443/`: ask or remember by typing, with each answer's notes and their similarity;
  browse, search and read notes, with clickable `[[links]]`, people and places, and the notes that link to each one
  (newest first); edit notes (an edit never overwrites a change made meanwhile, in Obsidian for instance);
  each note's history, with any version viewable and restorable; pair a new device from the browser, unpair
  devices; change speech, voice, language and embedding models and the similarity cutoff without a restart (each
  change is tried first and kept in `config.toml`, comments included). A browser pairs with a one-time code like any
  client, and signing out unpairs it.
- **Recall**: ask a question by voice or text. The language model answers from the notes found, using only what
  they say, and says "Your notes don't say" when they don't hold the answer; without a model, the best note is read
  back in your own words ("Your wife is…"), never by its title. Keyword and
  meaning search (embeddings, `nomic-embed-text` by default) are combined; names, nicknames and time phrases
  ("the other day", "last month") narrow the search. It says when nothing matches instead of guessing.
  Answers come with the ranked list of notes found and each one's similarity to the question (shown, not spoken).
  `mymind ask` does the same on the server and says how the answer was made; `mymind eval --answers` scores the
  model's answers and counts replies that weren't answers; `mymind eval --sweep` helps set
  how close a match by meaning must be (`[embedding] min_similarity`, 0.6 for `nomic-embed-text`).
- **Remember** by voice or typed text (`mymind-client say`). Rules recognise common phrasings instantly; a local
  language model (any OpenAI-compatible server, such as Ollama) handles the rest and fills in title, type, date
  and names. Without a model, rules still work.
- Spoken dates ("the other day", "last Tuesday") are resolved from when you spoke.
- Names are matched to your notes by alias and sound-alike spelling; new or uncertain names are confirmed one
  question at a time, and pages for people and places are created when you say yes.
- `mymind bench-parser`: compares language models on accuracy and speed.
- Dates and names the model didn't hear in your words are ignored.
- Push-to-talk client for macOS and Windows (Linux where a tray is available): menu-bar icon, configurable
  shortcut (tap or hold), chirps, spoken replies, offline queue, and `toggle`, `start` and `stop` for other triggers.
- `mymind-client mic-test` and `devices`, and a warning when the microphone sends silence.
- Server with device pairing (one-time code) and TLS with certificate pinning; streaming speech-to-text (Whisper)
  and text-to-speech (macOS voices or Piper). Recordings are not kept.
- Markdown notes with full-text search, a folder watcher that re-indexes outside edits, and automatic version
  history (git, no git install needed).
- A seeded test vault and query set (`mymind seed-test-vault`, `mymind eval`).

### Changed
- The client's log no longer has a line for every request it makes to the server.

### Fixed
- A yes or no with more words ("Yes, please.", "No, thanks.") now answers a waiting question, such as
  whether to create a page for a new name, instead of being taken for a question about your notes.
- "I couldn't find …" no longer ends in two full stops.
- macOS: a shortcut without Accessibility permission no longer fails silently. Setup, the tray menu and
  `mymind-client shortcut` say which program to switch on, and the shortcut works as soon as you do, with no restart.
- Models that think before answering (such as qwen3.5) now answer the parser directly instead of running out of
  room while thinking and answering nothing. A model that answers nothing says so, rather than "not reachable".
- The server answers as soon as it starts; the speech model (a download, the first time) loads in the background.
- Ctrl-C stops a `mymind` or `mymind-client` command with a word instead of a traceback.
- Starting at login that the system refuses (as on a Mac with no one at its screen) now says so, and why.
