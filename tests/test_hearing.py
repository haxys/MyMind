"""Names given to speech recognition, and comparing engines on sentences read aloud."""

from dataclasses import replace
from datetime import date, datetime, timedelta

import numpy as np
import pytest

from mymind import cli
from mymind.client.reading import record_sentences
from mymind.core.card import CardDraft, EntityKind
from mymind.speech.audio import float_to_pcm16, write_wav
from mymind.speech.hearing import recordings, score, write_sentences

TODAY = date(2026, 12, 19)


def mention(memory, name, days_ago, times=1):
    when = datetime.fromisoformat(f"{TODAY}T09:00:00+00:00") - timedelta(days=days_ago)
    for i in range(times):
        text = f"Lunch {i} with {name}, {days_ago} days ago."
        memory.remember(CardDraft(text, text, text, people=[name]), when)


# --- which names go first ---------------------------------------------------------------------------------------------


def test_names_used_most_and_most_recently_come_first(empty_memory):
    empty_memory.add_entity(EntityKind.PERSON, "Nobody Mentions")
    mention(empty_memory, "Long Ago", days_ago=900, times=3)
    mention(empty_memory, "Yesterday", days_ago=1)
    mention(empty_memory, "All The Time", days_ago=1, times=4)
    names = empty_memory.index.names_by_use(TODAY)
    assert names == ["All The Time", "Yesterday", "Long Ago", "Nobody Mentions"]


def test_a_nickname_counts_for_the_person(empty_memory):
    rel = empty_memory.add_entity(EntityKind.PERSON, "Robert")
    empty_memory.edit_card(rel, lambda c: replace(c, meta={**c.meta, "aliases": ["Bob"]}), "alias")
    mention(empty_memory, "Alice", days_ago=1, times=2)
    mention(empty_memory, "Bob", days_ago=1, times=2)
    mention(empty_memory, "Robert", days_ago=1)
    assert empty_memory.index.names_by_use(TODAY) == ["Robert", "Alice"]


# --- sentences and recordings -----------------------------------------------------------------------------------------


def test_sentences_are_made_with_your_names_common_and_rare(tmp_path):
    people = [f"Person{i}" for i in range(100)]
    sentences = write_sentences(tmp_path, {"person": people, "place": ["Lisbon"], "project": ["Shed"]})
    assert len(sentences) == 30
    text = " ".join(sentences)
    assert "{" not in text
    assert "Person0 " in text
    assert any(f"Person{i}" in text for i in range(80, 100))
    assert (tmp_path / "sentences.txt").read_text().splitlines() == sentences


def test_a_sentence_needing_a_kind_you_have_none_of_is_left_out(tmp_path):
    sentences = write_sentences(tmp_path, {"person": ["Alice"]})
    assert sentences
    assert all("Alice" in s and "{" not in s for s in sentences)


class Mic:
    def __init__(self, *seconds):
        self.seconds = list(seconds)

    def start(self):
        pass

    def stop(self):
        return float_to_pcm16(np.full(int(16000 * self.seconds.pop(0)), 0.1, dtype=np.float32))


def answers(*lines):
    left = list(lines)
    return lambda _prompt: left.pop(0) if left else ""


def test_each_sentence_is_recorded_once_and_you_can_go_on_later(tmp_path):
    def say(_line):
        pass

    assert record_sentences(["One.", "Two."], tmp_path, "desk", Mic(1, 1), ask=answers(), say=say) == 2
    assert record_sentences(["One.", "Two.", "Three."], tmp_path, "desk", Mic(1), ask=answers(), say=say) == 1
    assert sorted(p.name for p in tmp_path.glob("*.wav")) == ["desk-01.wav", "desk-02.wav", "desk-03.wav"]


def test_a_slip_can_be_recorded_again_and_one_too_short_is(tmp_path):
    mic = Mic(0.1, 1, 2)
    record_sentences(["One."], tmp_path, "desk", mic, ask=answers("", "", "", "", "r"), say=lambda _line: None)
    assert (tmp_path / "desk-01.wav").stat().st_size > 2 * 32000  # the third try, two seconds long
    assert mic.seconds == []


# --- scoring ----------------------------------------------------------------------------------------------------------


class Engine:
    """Hears names right only when told them, and never the last word of a clip from the laptop."""

    name = "engine"

    def load(self):
        pass

    def transcribe(self, audio, hints=None, language=None):
        heard = "lunch with Zanele at Blue Door" if hints else "lunch with Sanelle at Blue Door"
        return heard if audio[0] > 0.3 else heard.removesuffix(" Door")


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "sentences.txt").write_text("Lunch with Zanele, at Blue Door.\n")
    for microphone, level in (("desk", 0.5), ("old-laptop", 0.1)):
        write_wav(tmp_path / f"{microphone}-01.wav", float_to_pcm16(np.full(16000, level, dtype=np.float32)))
    write_wav(tmp_path / "desk-09.wav", b"")  # no such sentence
    return tmp_path


def test_words_and_names_are_scored_for_each_microphone(folder):
    names = ["Blue Door", "Zanele", "Bongani"]
    told = score(Engine(), recordings(folder), names, hints=True)
    assert (told["desk"].wrong_words, told["desk"].words) == (0, 6)
    assert (told["desk"].right_names, told["desk"].names) == (2, 2)
    assert (told["old-laptop"].wrong_words, told["old-laptop"].right_names) == (1, 1)
    untold = score(Engine(), recordings(folder), names, hints=False)
    assert (untold["desk"].wrong_words, untold["desk"].right_names) == (1, 1)
    assert "Sanelle" in untold["desk"].mistakes[0]


def run(capsys, state, *argv):
    code = cli.main(["--state", str(state), *map(str, argv)])
    out = capsys.readouterr()
    return code, out.out + out.err


def test_bench_hearing_writes_the_sentences_then_compares_engines(capsys, tmp_path, vault):
    state, folder = tmp_path / "state", tmp_path / "hearing"
    run(capsys, state, "init", "--vault", vault)
    code, out = run(capsys, state, "bench-hearing", folder)
    assert code == 0
    assert "record-sentences" in out

    code, out = run(capsys, state, "bench-hearing", folder)
    assert code == 1
    assert "no recordings" in out

    write_wav(folder / "desk-01.wav", float_to_pcm16(np.full(16000, 0.1, dtype=np.float32)))
    code, out = run(capsys, state, "bench-hearing", folder, "--engine", "dummy", "--engine", "magic")
    assert code == 1  # one engine couldn't be tried
    assert "dummy, desk, told your names" in out
    assert "magic: unknown stt backend" in out
