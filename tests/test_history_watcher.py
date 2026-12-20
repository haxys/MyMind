from conftest import wait_for
from mymind.core.card import CardDraft
from mymind.core.service import MemoryService


def test_remember_writes_indexes_and_commits(vault, tmp_path):
    e = MemoryService(vault, tmp_path / "s", commit_quiet_s=0.2)
    e.scan()
    draft = CardDraft(
        "Tried the new ramen place", raw="Went to the ramen place with Theo.", people=["Theo"], device="laptop"
    )
    note_id, rel = e.remember(draft)
    assert (vault / rel).exists()
    assert e.find("ramen")[0].note.id == note_id
    message = e.history.log(1)[0].message  # what `mymind history` shows
    assert "Tried the new ramen place" in message
    assert "laptop" in message
    e.close()


def test_outside_edits_are_reindexed_and_batched_into_one_commit(vault, tmp_path):
    e = MemoryService(vault, tmp_path / "s", watch_quiet_s=0.2, commit_quiet_s=0.5)
    e.scan()
    before = len(e.history.log(100))
    e.start_watching()
    try:
        a = next(vault.glob("cards/*-new-car-tires.md"))
        b = next(vault.glob("cards/*-dentist-says-floss-more.md"))
        a.write_text(a.read_text().replace("Michelin", "Bridgestone"))
        b.write_text(b.read_text().replace("June", "July"))
        assert wait_for(lambda: e.find("Bridgestone") and e.find("July"), 10)
        assert wait_for(lambda: len(e.history.log(100)) == before + 1, 10)
        assert e.history.log(1)[0].message.startswith("external edit:")
        b.unlink()
        assert wait_for(lambda: e.index.get("test-a43") is None, 10)
    finally:
        e.close()


def test_audio_is_not_versioned(vault, tmp_path):
    e = MemoryService(vault, tmp_path / "s")
    e.history.commit("baseline")
    before = len(e.history.log(100))
    (vault / "audio").mkdir(exist_ok=True)
    (vault / "audio" / "clip.opus").write_bytes(b"x")
    e.history.commit("audio only")
    assert len(e.history.log(100)) == before
    e.close()
