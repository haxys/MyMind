from mymind.core.index import SearchFilters
from mymind.core.service import MemoryService
from mymind.testdata.seed import FRIEND, NEIGHBOR, NICKNAME


def ids(hits):
    return [h.note.id for h in hits]


def test_scan_and_keyword_search(vault, tmp_path):
    e = MemoryService(vault, tmp_path / "s", history=False)
    stats = e.scan()
    assert stats["indexed"] == 182
    assert e.scan() == {"indexed": 0, "unchanged": 182, "removed": 0}
    assert ids(e.find("lemon cake secret"))[0] == "test-a07"
    e.close()


def test_filters_people_alias_and_dates(vault, tmp_path):
    e = MemoryService(vault, tmp_path / "s", history=False)
    e.scan()
    # "Annie" is an alias of Annabel; Andy and Amy must not match
    hits = e.find("", SearchFilters(people=(NICKNAME,), since="2026-12-01"))
    assert set(ids(hits)) == {"test-a01", "test-a31", "test-a35"}
    hits = e.find("movie", SearchFilters(people=(NEIGHBOR,)))
    assert ids(hits) == ["test-a06"]
    e.close()


def test_links_and_backlinks(vault, tmp_path):
    e = MemoryService(vault, tmp_path / "s", history=False)
    e.scan()
    assert "test-a02" in {b["id"] for b in e.index.backlinks("test-a01")}  # a02 links to a01
    back = {b["id"] for b in e.index.backlinks("test-a02")}
    assert {"test-a29", "test-a30"} <= back
    # Entity pages get backlinks from cards that list them in frontmatter
    annabel = e.index.resolve(FRIEND)[0]
    assert {"test-a01", "test-a31"} <= {b["id"] for b in e.index.backlinks(annabel.id)}
    e.close()


def test_edit_rename_and_delete_keep_index_consistent(vault, tmp_path):
    e = MemoryService(vault, tmp_path / "s", history=False)
    e.scan()
    path = next(vault.glob(f"cards/*-watched-arrival-with-{FRIEND.lower()}.md"))
    path.write_text(path.read_text().replace(FRIEND, NEIGHBOR))
    e.on_file_changed(path)
    assert "test-a01" in ids(e.find("", SearchFilters(people=(NEIGHBOR,))))

    new = path.with_name("renamed.md")
    path.rename(new)
    e.on_file_deleted(path)
    e.on_file_changed(new)
    assert e.index.get("test-a01").path == "cards/renamed.md"  # same id survives a rename

    new.unlink()
    e.on_file_deleted(new)
    assert e.index.get("test-a01") is None
    e.close()


def test_duplicate_ids_do_not_clobber(vault, tmp_path):
    e = MemoryService(vault, tmp_path / "s", history=False)
    e.scan()
    before = sum(e.index.count().values())
    src = next(vault.glob("cards/*-airport-parking-spot.md"))
    copy = src.with_name("copy-of-parking.md")
    copy.write_text(src.read_text())  # e.g. duplicated in Obsidian
    e.on_file_changed(copy)
    assert e.index.get("test-a44").path == src.relative_to(vault).as_posix()
    assert sum(e.index.count().values()) == before + 1  # the copy is indexed too, under its own id
    e.close()


def test_unindexed_folders_are_ignored(vault, tmp_path):
    (vault / ".obsidian").mkdir()
    (vault / ".obsidian" / "x.md").write_text("# hidden")
    (vault / "inbox").mkdir(exist_ok=True)
    (vault / "inbox" / "y.md").write_text("# queued")
    e = MemoryService(vault, tmp_path / "s", history=False)
    assert e.scan()["indexed"] == 182
    e.close()
