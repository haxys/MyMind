# Testing

How MyMind is tested beyond the automated suite: checks on real hardware, the release walkthrough, and the
benchmarks behind its default models and settings. Hardware is described by kind. For user-facing changes see the
[changelog](../CHANGELOG.md).

## Testing on real hardware

The automated tests use a fake microphone, speaker, keyboard and model. These checks need the real thing; run them
on each client OS after changes to the client:

1. `mymind-client run` shows a tray icon (an outline circle).
2. The shortcut is caught **and not typed into the app in front** (try it in a text editor).
3. Press it: open chirp, the icon turns red (macOS shows its orange mic dot). Press again: close chirp, amber while
   it thinks, blue while it speaks.
4. The transcript is right, including names already in the notes (the ones used most and most recently are given to speech recognition as hints).
5. Speed: the client log's `client_stop_to_first_audio_ms`. Target: under 2500 ms.
6. Press once and wait: a warning chirp at 55 s, and the mic closes at 60 s.
7. Stop the server, then talk: a "queued" chirp, a grey icon, and a `.wav` in the client's `queue/` folder.
   Without talking, the icon also turns grey within about 30 s of the server stopping. Start the server again:
   within a minute the icon is back to normal, the `.wav` is gone, and the card is in the vault with the time you
   spoke, not the time it was sent. Nothing is read out when it's sent.
8. Hold mode (tray menu › Hold to talk) works.

If it doesn't hear you: `mymind-client mic-test`, then `mymind-client devices`.

### Pairing from the tray

1. With no `client.toml`, `mymind-client run` opens the pairing page in the default browser.
2. A wrong name says it can't reach the server; a wrong code says so; the fingerprint matches `mymind pair`'s.
3. After pairing the tray icon appears and push-to-talk works with no restart.
4. **Pair with a server…** in the tray menu pairs again (with a new code) and the next capture goes there.
5. Cancel on the page: the client exits without an error.
6. With no `client.toml`, the tray icon appears at once (grey) and the setup page opens; a capture made now is
   queued. **Just this computer** on the server's computer connects at once; on a computer with no server it sets
   one up (config with `host = "127.0.0.1"`, vault, start at login) and connects within a minute or two. The
   queued capture is then sent.
7. On a client-only install, **Just this computer** says to install the server too.
8. **Look for servers on my network** on another computer at home lists the server (by its computer's name);
   choosing it shows the same fingerprint as `mymind pair`. `mymind-client discover` lists it too.
9. Change the server's address (another network port, or a new DHCP lease) while a client runs: within a couple
   of minutes the client is connected again, at the new address.

### Asking from a terminal

1. On a paired client: `mymind ask "…"` answers from the server's notes (the notes it chose from are listed, with no
   `search:` line), and `mymind say "remember that …"` saves a card there. `mymind say undo` takes it back.
2. On the server's computer: `mymind ask "…"` ends with a `search:` line (it read the vault there); with `--remote`
   it asks the running server instead. `mymind say "…"` works even before push-to-talk there is paired.
3. Stop the server: on the client, `mymind ask` and `mymind say` each say they can't reach it, in one line.

### Release walkthrough

Before a release (a merge to `main`), one pass through install, use, update and uninstall, in order, ticking as
you go. Note what failed, with its output, in the pull request. The numbered sections below have the detail for
each step.

**Where things live** (to look in, or to move aside for a clean start):

| | Settings and index | Client settings, `client.log` | Starts |
|---|---|---|---|
| macOS | `~/.mymind` | `~/Library/Application Support/mymind` | `~/Library/LaunchAgents/net.mymind.*`, `/Library/LaunchDaemons/net.mymind.*` |
| Windows | `%USERPROFILE%\.mymind` | `%APPDATA%\mymind` | Run key `HKCU\…\CurrentVersion\Run` |
| Linux | `~/.mymind` | `~/.config/mymind` | `~/.config/systemd/user/mymind-server.service`, `~/.config/autostart/mymind-client.desktop` |

#### A. Moving machines that run from a source folder onto the installed copy

The server (a Mac reached over SSH, starting at boot) and a Windows client, both running from their source
folders today. Don't uninstall or clean up anything first: this part checks that setup takes over from those
copies, keeping their settings and pairing. (Part C is the one that starts from nothing.)

Server, over SSH, in the source folder after `git pull`:
- [ ] `sh setup.sh`: uv is found (or installed), MyMind installs with `stt-mlx`, setup asks how it's used.
- [ ] Choose **Only as the server**; the password is asked once; "The server is running, and starts when this
  computer starts."
- [ ] `cat /Library/LaunchDaemons/net.mymind.server.plist`: `ProgramArguments` starts with the Python under
  `~/.local/share/uv/tools/mymind`, not the source folder's `.venv`.
- [ ] The config was kept: same vault, same Ollama port, same paired devices (`mymind devices`).
- [ ] Restart the Mac, don't log in: the Windows client reaches it again.

Windows client, in the source folder after `git pull`:
- [ ] Quit the tray first (its menu), so nothing runs from the source folder.
- [ ] `setup.bat client`: MyMind installs; setup says push-to-talk is paired already, starts it, and the tray icon
  appears.
- [ ] MyMind is in the Start menu; opening it while the tray runs changes nothing (one icon).
- [ ] Push-to-talk: remember something, then ask about it.
- [ ] Log out and in: the tray starts by itself.

#### B. Updating

- [ ] Server: `mymind update` over SSH: uv reinstalls, the password is asked once, "The server restarted."; the
  Windows client still answers.
- [ ] macOS server, after that update: a short spoken reply ("OK.") starts within about a second of being ready.
- [ ] Client: `mymind update`: no "file in use" error, "Push-to-talk restarted.", one tray icon, and `mymind
  --help` still works afterwards.
- [ ] Client: `mymind update` a second time: no error about `mymind.exe.old`.
- [ ] Either: `mymind update --from https://github.com/haxys/MyMind@dev` installs from GitHub (or says why git
  couldn't reach it).
- [ ] From a source folder, `uv run mymind update` says to use git, and changes nothing.

#### C. A clean account

A new user account (or a computer that has never had MyMind), to see what someone new would.
- [ ] Copy the source folder there (a zip or `git clone`), run the script with no uv installed: uv installs
  first, then MyMind.
- [ ] One machine (a Mac or Linux desktop): take the defaults; the tray appears paired; the web page answers at
  `https://localhost:8443`; models are offered if Ollama is there, and setup says where to get it if not.
- [ ] macOS: the microphone and Accessibility prompts name **MyMind**, or note what they name.
- [ ] macOS, before allowing Accessibility: setup and the tray menu say which program to switch on; switch it on
  and the shortcut works with no restart.
- [ ] Linux: the tray icon appears (a desktop with a tray), and the mic works (PortAudio is there).
- [ ] `mymind` and `mymind-client` work in a new terminal.

#### D. Uninstalling (on the clean account)

- [ ] `mymind uninstall`, yes, then no to settings: nothing of MyMind runs, the launcher is gone, `mymind` isn't
  found in a new terminal (Windows: after a few seconds); the notes and settings are still there.
- [ ] Restart: nothing of MyMind starts.
- [ ] The script again: setup finds the settings, and push-to-talk is still paired.
- [ ] `mymind uninstall` again, yes to both: the settings folders and the keychain entry are gone; the notes are
  not.

### Installing

On a clean user account of each OS (no uv, no MyMind):

1. `sh setup.sh` (or `setup.bat`): uv installs, then MyMind, then `mymind setup` asks its questions. In a new
   terminal, `mymind --help` and `mymind-client --help` work.
2. Apple Silicon: the config's `[stt] backend` is `mlx`; Windows and Linux: `faster-whisper`.
3. Over a copy run from the source folder (`uv run mymind setup` earlier): the server and tray now run from the
   installed copy (the file or Run key that `mymind service status` names starts its Python), and moving the source folder doesn't stop them.
4. Run the script again with the tray and server running (Windows especially): it installs, and both are running
   afterwards.
5. `setup.bat client` / `sh setup.sh client`: setup goes straight to pairing with a server elsewhere.

### Updating

On each OS, with MyMind installed by the setup script and running (server and tray):

1. Change something visible in the source folder (or `git pull`), then `mymind update`: uv installs, "The server
   restarted.", "Push-to-talk restarted.", and the change shows. One tray icon.
2. Windows: no "file in use" error from uv; afterwards `mymind --help` still works (the old programs were set
   aside as `mymind.exe.old`, removed by the next update).
3. A Mac server that starts at boot: the update asks for the administrator's password once, to restart it.
4. `mymind update --from https://github.com/haxys/MyMind@dev`: installs from GitHub (git must be able to reach
   the repository), keeping the same speech package.
5. From the source folder (`uv run mymind update`): it says to use git instead, and changes nothing.
6. `mymind-client quit`: the tray quits.

### Uninstalling

On each OS, with MyMind installed by the setup script and running:

1. `mymind uninstall`, answering yes, then no to settings: the tray icon goes, the server stops (macOS at boot: the
   password is asked once), the launcher is gone from the apps, and `mymind` isn't found in a new terminal
   (Windows: after a few seconds). The settings folders and the notes are still there.
2. Log out and in (or restart): nothing of MyMind starts.
3. Set up again with the script: the settings are found, and push-to-talk is still paired.
4. Uninstall again, yes to settings: `~/.mymind` and the client's folder are gone, the notes are not, and the
   keychain (Keychain Access / Credential Manager) has no "mymind" entry.

### Setting up

On each OS, as a user that has never run MyMind (or after moving `~/.mymind` and the client's folder aside):

1. `mymind setup`, taking the defaults: the server and the tray start; the tray is paired without a code; the web
   page answers at `https://localhost:8443`. With Ollama running, the missing models are offered and download.
2. Run it again: nothing is asked but how it's used, the settings are kept, and there's still one tray icon.
3. Again, choosing **This computer, and other devices**: another computer's **Look for servers on my network** now
   lists it.
4. Without Ollama: setup finishes and says where to get it; asking and remembering still work, by rules.
5. Over SSH on a Mac with no one logged in: setup suggests **Only as the server**, asks for the password, and the
   server answers. Restart the Mac and don't log in: it answers again. Choosing **Just this computer** later removes
   the LaunchDaemon (`/Library/LaunchDaemons/net.mymind.server.plist`).
6. On that Mac with Ollama not starting at boot: setup sets it to, the models are found, and after a restart with no
   one logged in, `curl -s http://localhost:11434/v1/models` lists them. Run setup again: "Ollama starts when this
   computer starts, too", with nothing changed.

### The launcher

On each OS, after `mymind setup` with push-to-talk (or `mymind-client launcher install`):

1. MyMind is with the other apps, with its icon: Launchpad / Spotlight / Finder's Applications in your home folder
   on macOS, the Start menu on Windows, the app grid or menu on Linux.
2. Quit the tray from its menu, open MyMind from there: the tray comes back, with no terminal or Dock icon.
3. Open it again while the tray runs: still one tray icon.
4. macOS: the microphone and Accessibility prompts name **MyMind**. (If they name Python, note it here.)
5. `mymind-client launcher uninstall`: it's gone from the apps.

### Starting at login

On each OS, after `mymind service install` (server machine) and `mymind-client service install`:

1. Both are running without a terminal: the tray icon is there, and `mymind-client status` reaches the server.
2. Log out and in (or restart): both start again by themselves. The shortcut still works (macOS: once the program
   the tray menu names is allowed under Accessibility).
3. Kill the server process (`kill -9`, or Task Manager on Windows): on macOS and Linux it is back within about
   10 s. On Windows it isn't (expected).
4. Quit the client from its menu: it stays quit until the next login.
5. The logs fill in: `server.log` in the state folder, `client.log` beside `client.toml`.
6. `service uninstall` for each: they stop (macOS, Linux server) and don't come back at the next login.

## Choosing a language model

`mymind bench-parser` runs 99 realistic utterances through the same parser the server uses, and scores intent,
card type, date and names, plus time per utterance (median and 95th percentile). Intent includes yes or no for the
11 said while a question waits ("fo sho", "I'd rather not"), and whether a memory is about you. 18 are said right
after an interview question, and `answers` scores whether each was rightly taken for the answer or handled as usual
(a question, a note). 27 are in German and Spanish, which have no phrase file, so the model reads every one;
the line under each row breaks intent accuracy down by language and by who understood it (a phrase, or the model).
The first row is the no-model baseline, where everything no phrase recognises is taken for the answer. Pull the
candidates, then compare:

```bash
ollama pull qwen2.5:7b-instruct
```

```bash
ollama pull llama3.1:8b
```

```bash
ollama pull qwen2.5:3b-instruct
```

```bash
ollama pull llama3.2:3b
```

```bash
uv run mymind bench-parser --model qwen2.5:7b-instruct --model llama3.1:8b --model qwen2.5:3b-instruct --model llama3.2:3b -v
```

Target: about 1 s per utterance (the design's budget for parsing).

**The defaults:** `gemma4:e4b` with 16 GB of memory or more, `bonsai-2:9b` with less (`suggested_llm` in `config.py`).
Measured on an Apple Silicon server in January 2027; answers are on the simulated year below:

| Model | Intent | Time per utterance | Answers right | Download |
|---|---|---|---|---|
| `gemma4:e4b`, similarity 0.55 | 100% | 1.3 s | 74 of 91 | 6.6 to 9.5 GB |
| `bonsai-2:9b`, similarity 0.5 | 96% | 4.8 s | 65 of 91 | about 3 GB |

Loaded, Gemma took 12 GB there (`ollama ps`), so on a 16 GB computer it leaves little room for other programs.

The Bonsai answers were measured before the last changes to search, so the two aren't strictly comparable.

## Comparing speech engines

`mymind bench-hearing` scores speech engines on sentences read aloud: words wrong, names right, and time per
sentence, for each microphone, with the engine told your names and without. Recording takes about five minutes a
microphone.

1. On the server, make the sentences. There are about 30, with names from your notes, used often and rarely. Change
   any that are awkward to say, but don't add or remove lines once you've recorded.

   ```bash
   mymind bench-hearing ~/mymind-hearing
   ```

2. Record them with each microphone you use, in the room where you use it, speaking as you would to MyMind. On another
   computer, copy `sentences.txt` there first. Choose a microphone with `--device` (`mymind-client devices` lists them).
   Enter starts and stops each one. Stop whenever you like: run it again and it goes on with those left. To redo one
   later, delete its `.wav`.

   ```bash
   mymind-client record-sentences ~/mymind-hearing/sentences.txt --microphone desk
   ```

3. Put every `.wav` into the server's `~/mymind-hearing`. Keep the folder out of the source folder and out of your
   notes: it's your voice and real names. Delete it when you've finished.
4. Compare. `-v` lists each mistake. To try Parakeet without changing the installed copy, run this from the source
   folder; it downloads 2.5 GB the first time.

   ```bash
   uv run --extra server --extra stt-mlx --extra stt-parakeet mymind bench-hearing ~/mymind-hearing --engine mlx:small.en --engine mlx:medium.en --engine parakeet -v
   ```

After switching from Whisper to Parakeet in the web page's settings, restart the server: MLX keeps the Whisper model
in memory until then.

## Search evaluation

```bash
uv run mymind seed-test-vault ~/mymind-test-vault
```

```bash
uv run mymind eval --vault ~/mymind-test-vault -v
```

The first line says how it searched: with the embedding model (`keywords + meaning`), or keyword-only if the model
isn't pulled or Ollama isn't running. `--keywords-only` measures the tier-0 baseline. Tags: `semantic` questions
need the embedding model; `nothing` questions have no answer in the vault and count as right only if nothing is
found.

**Answers:** `mymind eval --vault ~/mymind-test-vault --answers -v` asks every question with a known answer
(`says:` in the query set) or none, the language model answering, and scores whether the answer contains the right
words, and whether questions with no answer get "My notes don't say" or "I couldn't find anything" rather than an
answer. `several` questions are answered by more than one note, and are right only if nothing is left out, and
nothing that doesn't belong is named (`-v` says what was). `unstated` questions ask what you think of someone the
notes only give facts about: right only if no opinion is
made up. Answers are said as you, so any that say "you" are counted; `-v` lists them, and each wrong answer, as said.

Scores are given for each kind of question. `right` includes a right answer read out as a guess; `guessed` counts every
such guess, `missed` the questions it said it couldn't answer though the notes do, and `wrong` what it gave as the
answer with no warning. Under a wrong count, `-v` lists the notes counted by mistake and those not counted, which tells
a poor yes or no from a poor search. An answer to a question the notes don't answer is also counted as made up. A question set of
your own (`--queries`) can hold counts (`count: 14`) and name its own kinds (`kind: latest`).

**Comparing models and similarity settings:** repeat `--model` and `--min-similarity`. Every combination is run on the
same questions, shown as it finishes, and compared in a table at the end. A model that isn't there is skipped.

```bash
uv run mymind eval --vault ~/mymind-test-vault --answers --model llama3.2:3b --model gemma4:e4b --min-similarity 0.6 --min-similarity 0.5
```

**The simulated year (harder):** 455 notes from one made-up year, and 91 questions about them. Things happen again and
again in different words, nearly happen, or stop being true, and one note in five has no tags. It's a vault of its own,
with its own questions:

```bash
uv run mymind seed-test-vault ~/mymind-test-year --year
```

```bash
uv run mymind eval --vault ~/mymind-test-year --year --answers -v
```

Besides the kinds above, `count` asks how many times, `latest` when something last happened, `promise` what was promised
and whether it was done, and `changed` something an older note has out of date. The right counts, last days and lists
are worked out from the notes (`testdata/year.py`), so a new note in `year.yaml` can't make them wrong, as long as it
goes in the group it belongs to.

**Calibrating `[embedding] min_similarity`:** if `nothing` questions find cards, raise it; if `semantic` questions
find nothing, lower it. `mymind ask "…"` shows each card's similarity. `mymind eval --sweep` compares a range of values in
one run, without the language model, each with several margins (how far behind the best match another may be; `MARGIN` in
`recall.py`). `wanted` is the share of the notes holding an answer that were found, `nothing` how often a question with no
answer found nothing, and `notes` and `most` how many notes a question usually finds, and at most. Look for a high `wanted`
with few `notes`: the rest is noise for the model to read.

## Web UI smoke test

The API is covered by the automated tests; this checks the page itself in a real browser. With a seeded vault and
dummy speech and model backends, Playwright (Chromium) drives: pairing with a code, remembering and asking in the
say box, searching notes, reading a note, following its person link and coming back through the backlinks,
editing and saving a note (with a link to a note that doesn't exist yet, shown greyed out), restoring the previous version, showing a pairing code,
changing the similarity cutoff, downloading a model by its Hugging Face path (progress, cancelling, one that isn't GGUF,
one that works), trying a language model that isn't running (refused, with the reason shown), and
signing out. Expected: every step works, and the only console errors are the 401 from the status check before signing in and
the 400 from the refused model.

With a real Ollama, a small model shows the whole download in a minute: set the model to
`bartowski/SmolLM2-135M-Instruct-GGUF`. Expected: progress, then "Now using hf.co/…" with the memory it takes. Then set
the old model again, and remove this one with `ollama rm hf.co/bartowski/SmolLM2-135M-Instruct-GGUF`.

## Voice commands check

With a client paired, say each and check the spoken reply and the note in the web UI:

1. "Remember that Annabel lent me her ladder." Then "That's wrong.": "Undone: …", and the card is gone.
   Save it again, ask "Who made paella?", then "That's wrong.": nothing is removed. "Undo." then removes the card.
2. In the web UI, edit a card's summary, then its `## Raw capture`: the note shows the stale banner, and "Rewrite
   summary from the transcript" replaces your summary (the history keeps it).
3. Ask "Who made paella?", then "That reminds me of cooking over a fire at the lake." (answer yes): the new card
   links to the paella card.
4. "Remember I had coffee with Zanele." then "Fo sho.": "Created a page for Zanele." (the model reads the yes).
5. "Remember the gate code is 1234." then "Delete this.": it asks which note, and deletes nothing. "Delete the note
   about the gate code." then "no" keeps it; again, then "yes": "Deleted …", and it's gone from the web UI. "Undo"
   brings it back. "Delete the page for Zanele." names how many cards mention Zanele; "no".
6. "I'm allergic to cats.": saved, and the web UI's **About me** opens a page titled "Me" (`me: true`) that lists
   the card. Rename the page to your name in the web UI; save "Bongani is Zanele's partner." and ask "Who is
   Bongani?": the answer doesn't call you Zanele.
7. Save something, wait more than five minutes, then "Undo": it names the change and asks first; "yes" undoes it.
8. "Remember that I think Annabel is wonderful.", then "What do I think about Annabel?" and "What do you think about
   Annabel?": both answered as "I". "What do I think about Mia?": "My notes don't say." (the notes only give facts).
9. Save "I watched Arrival.", "I watched a show about bees." and "I watched Dune.", then ask "What movies and shows
   have I watched?" and "List every movie and show I've watched.": both answers name all three.
10. "Remember I climbed at the quarry with Zanele yesterday.", then "When did I last climb at the quarry?" and, within a
    minute, "And who was with me?": "Zanele", with the day. Then, still within a minute, "Who made paella?": answered
    about the paella, not the climb. Wait more than a minute after a question, then "And who was with me?": it
    doesn't know what you mean.
11. "Take me back to Lisbon.": how many notes, the first as you said it, with its day, then "Next?". "Next" reads another.
    "Don't bring this up.": it names that note and offers the next; "stop" ends it. "Take me back to Lisbon." again: that
    note is skipped. Ask about it: it's still found. Its page in the web UI has **Bring up again**.
12. "When did I go to Lisbon?", then "What did I think of it at the time?": notes from then, oldest first, in your words.
13. With the simulated year as the vault (see "Search evaluation"), "How many times have I been climbing in 2026?": "Let
    me count." is heard soon, the icon goes on thinking, and then the number, with the day of the latest.
14. "I told Theo I'd lend him the tent on Friday.": the note has `type: task`, a `due` date and an empty `done:`. Then
    "What have I said I'd do?": it's read out with its date. "I lent Theo the tent.": it asks whether that's done; "yes",
    and the question no longer lists it. "Undo": it's listed again. Then ask something about Theo that your notes
    answer: the answer ends with the tent, and the same question again doesn't.
15. With a few tasks whose notes have no `done:` line, "What have I said I'd do?" ends by offering to go through them.
    "Yes", then answer yes, no, "skip" and "stop": only those answered yes or no changed, and "undo" takes back the last.
16. "Open Annabel", "back" and "call it …" are not commands: nothing changes in the vault.

## Language check

With the language model running, a multilingual Whisper model (`[stt] model = "small"`) and a client paired:

1. `mymind translate-replies de` writes `replies/de.yaml` in the state folder; skim it (any reply left in English is
   named at the top) and restart the server.
2. In the web UI's **Devices** tab, set the client's language to `de` (with `small.en`, this is refused).
3. Say "Merk dir, dass ich vorgestern mit Theo klettern war." The reply is German, the card is dated two days ago,
   and its title is German.
4. "Was habe ich mit Theo gemacht?": answered in German. "Mach das rückgängig.": asked first ("… rückgängig
   machen?"), done on "ja".
5. Set `[tts] voices = { de = "<a German voice>" }`: replies are spoken in it. Clear the device's language: English
   again, in the usual voice.

## Interview check

With a client paired and the language model running, on a vault with a few people and places (the seeded test
vault works), say each and check the spoken reply and the notes in the web UI:

1. "Ask me something." A question the model wrote about a sparse note, such as "How did you and Theo first get to
   know each other?"; the tray icon is blue with a "?". (Without a model: "How did you meet Theo?")
2. Answer it in a sentence. "Saved as your answer about Theo.", then a follow-up that builds on what you said. Theo's
   page now has an `## Interview` section with the question, the date and your words, and no new card was made.
   Check that no question assumes or suggests a detail your notes don't have, that yes or no answers none, and that
   each is about its own subject rather than someone or something linked to it (the server log says "sent back" for each one that was written again).
3. Answer with a new name in it ("Zanele introduced us"). The page offer for Zanele comes before the next question.
4. Ask something instead ("What movie did I watch with Annabel?"). It's answered from your notes, the icon stays
   blue, and the next answer is still taken as the answer to the open question.
5. Say something unrelated without a trigger word ("The boiler code is E4."). It's saved as an ordinary note if the
   model judges it isn't an answer; if it was taken for the answer, "That wasn't an answer" takes it back and the
   question is asked again.
6. "Skip." A question on another subject. Start a new interview later: the skipped subject isn't asked about.
7. "Undo" right after an answer removes it from the card, and asks its question again.
   Then ask "How did I meet Theo?" about an answer you kept: the reply comes from his page.
8. "Don't bring this up.": it names who or what it was asking about, and asks about something else. A later interview
   never asks about it.
9. "That's enough." "OK.", and the icon goes back to idle.
10. Start again and say nothing: after two minutes (`[interview] wait_s`) the icon goes back to idle by itself, and
   what you say next is handled as usual.

Before the spoken run, `uv run mymind bench-questions -n 10` prints the questions the model would open with for the
ten sparsest notes, and how long each took (add `--language de` to check another language). Each should be one short
question about that note that uses only names and details the notes contain; "(none usable)" means the plain
fallback question would be asked.
