"""The web UI's API, as a browser uses it: log in with a pairing code, then a cookie carries the session."""

import pytest
from fastapi.testclient import TestClient

from mymind.certs import fingerprint
from mymind.server.app import create_app
from mymind.server.auth import Devices
from mymind.server.tls import ensure_cert
from mymind.testdata.seed import FRIEND, NEIGHBOR

SAFE = {"X-MyMind": "1"}  # browsers' changes must carry it; another site's form can't set it


@pytest.fixture
def browser(cfg):
    with TestClient(create_app(cfg, watch=False), base_url="https://testserver") as c:
        yield c


def _log_in(cfg, browser, device="kitchen browser"):
    code = Devices(cfg.state_dir).new_code()
    r = browser.post("/api/login", json={"code": code, "device": device})
    assert r.status_code == 200
    return r


def _paella_path(browser):
    return browser.get("/api/notes", params={"q": "paella"}).json()["notes"][0]["path"]


def test_the_page_is_served_and_its_api_needs_a_login(browser):
    page = browser.get("/")
    assert page.status_code == 200
    assert "MyMind" in page.text
    assert "default-src 'self'" in page.headers["content-security-policy"]
    assert browser.get("/api/notes").status_code == 401


def test_a_pairing_code_logs_the_browser_in_with_a_cookie_scripts_cant_read(cfg, browser):
    r = _log_in(cfg, browser)
    cookie = r.headers["set-cookie"].lower()
    assert "httponly" in cookie
    assert "secure" in cookie
    assert "samesite=strict" in cookie
    assert "token" not in r.json()
    assert browser.get("/api/status").json()["device"] == "kitchen browser"


def test_a_wrong_code_does_not_log_in(browser):
    assert browser.post("/api/login", json={"code": "000000", "device": "x"}).status_code == 403
    assert browser.get("/api/status").status_code == 401


def test_logging_out_ends_the_session_for_good(cfg, browser):
    _log_in(cfg, browser)
    token = browser.cookies.get("mymind")
    assert browser.post("/api/logout", headers=SAFE).status_code == 200
    assert browser.get("/api/status").status_code == 401
    browser.cookies.set("mymind", token, domain="testserver")
    assert browser.get("/api/status").status_code == 401  # the old cookie no longer works
    assert "kitchen browser" not in Devices(browser.app.state.devices.state_dir).list()


def test_changes_from_a_browser_need_the_mymind_header(cfg, browser):
    _log_in(cfg, browser)
    path = _paella_path(browser)
    note = browser.get("/api/note", params={"path": path}).json()
    body = {"path": path, "text": note["text"] + "\nMore saffron.\n", "version": note["version"]}
    assert browser.put("/api/note", json=body).status_code == 403
    assert browser.post("/api/text", json={"text": "remember that x"}).status_code == 403
    assert browser.put("/api/note", json=body, headers=SAFE).status_code == 200


def test_browse_search_and_read_notes(cfg, browser):
    _log_in(cfg, browser)
    recent = browser.get("/api/notes").json()["notes"]
    assert len(recent) > 10
    dates = [n["occurred"] or n["created"] or "" for n in recent]
    assert dates == sorted(dates, reverse=True)
    events = browser.get("/api/notes", params={"type": "person"}).json()["notes"]
    assert events
    assert {n["type"] for n in events} == {"person"}
    path = _paella_path(browser)
    note = browser.get("/api/note", params={"path": path}).json()
    assert "paella" in note["text"].lower()
    assert note["title"]


def test_an_edit_is_saved_searchable_and_in_history(cfg, browser):
    _log_in(cfg, browser)
    path = _paella_path(browser)
    note = browser.get("/api/note", params={"path": path}).json()
    edited = note["text"] + "\nServed with gremolata.\n"
    r = browser.put("/api/note", json={"path": path, "text": edited, "version": note["version"]}, headers=SAFE)
    assert r.status_code == 200
    assert (cfg.vault / path).read_text(encoding="utf-8") == edited
    assert browser.get("/api/notes", params={"q": "gremolata"}).json()["notes"][0]["path"] == path
    history = browser.get("/api/history", params={"path": path}).json()["versions"]
    assert "kitchen browser" in history[0]["message"]
    assert len(history) >= 2


def test_an_edit_made_elsewhere_meanwhile_is_not_overwritten(cfg, browser):
    _log_in(cfg, browser)
    path = _paella_path(browser)
    note = browser.get("/api/note", params={"path": path}).json()
    (cfg.vault / path).write_text(note["text"] + "\nEdited in Obsidian.\n", encoding="utf-8")
    body = {"path": path, "text": "mine", "version": note["version"]}
    assert browser.put("/api/note", json=body, headers=SAFE).status_code == 409
    assert "Edited in Obsidian" in (cfg.vault / path).read_text(encoding="utf-8")


def test_an_old_version_can_be_read_and_restored(cfg, browser):
    _log_in(cfg, browser)
    path = _paella_path(browser)
    original = browser.get("/api/note", params={"path": path}).json()
    body = {"path": path, "text": "Oops, wiped.\n", "version": original["version"]}
    browser.put("/api/note", json=body, headers=SAFE)
    old = browser.get("/api/history", params={"path": path}).json()["versions"][1]
    then = browser.get("/api/note", params={"path": path, "version": old["sha"]}).json()
    assert then["text"] == original["text"]
    r = browser.post("/api/restore", json={"path": path, "sha": old["sha"]}, headers=SAFE)
    assert r.status_code == 200
    assert (cfg.vault / path).read_text(encoding="utf-8") == original["text"]
    assert browser.get("/api/notes", params={"q": "wiped"}).json()["notes"] == []


def test_a_deleted_note_is_gone_and_can_be_put_back(cfg, browser):
    _log_in(cfg, browser)
    path = _paella_path(browser)
    note = browser.get("/api/note", params={"path": path}).json()
    r = browser.delete("/api/note", params={"path": path, "version": note["version"]}, headers=SAFE)
    assert r.status_code == 200
    assert not (cfg.vault / path).exists()
    assert path not in [n["path"] for n in browser.get("/api/notes", params={"q": "paella"}).json()["notes"]]
    assert (
        browser.post("/api/restore", json={"path": path, "sha": r.json()["restore"]}, headers=SAFE).status_code == 200
    )
    assert (cfg.vault / path).read_text(encoding="utf-8") == note["text"]


def test_a_note_can_be_kept_quiet_and_brought_up_again(cfg, browser):
    _log_in(cfg, browser)
    path = _paella_path(browser)

    def bring_up(wanted, version):
        body = {"path": path, "version": version, "wanted": wanted}
        return browser.post("/api/bring-up", json=body, headers=SAFE)

    before = browser.get("/api/note", params={"path": path}).json()
    r = bring_up(False, before["version"])
    quiet = browser.get("/api/note", params={"path": path}).json()
    assert quiet["meta"]["bring_up"] is False
    assert r.json()["version"] == quiet["version"]
    assert bring_up(True, before["version"]).status_code == 409  # it changed since
    bring_up(True, quiet["version"])
    assert "bring_up" not in browser.get("/api/note", params={"path": path}).json()["meta"]


def test_a_note_changed_since_it_was_opened_is_not_deleted(cfg, browser):
    _log_in(cfg, browser)
    path = _paella_path(browser)
    note = browser.get("/api/note", params={"path": path}).json()
    (cfg.vault / path).write_text(note["text"] + "\nEdited in Obsidian.\n", encoding="utf-8")
    r = browser.delete("/api/note", params={"path": path, "version": note["version"]}, headers=SAFE)
    assert r.status_code == 409
    assert (cfg.vault / path).exists()
    assert (
        browser.delete("/api/note", params={"path": "cards/nothing.md", "version": "x"}, headers=SAFE).status_code
        == 404
    )


@pytest.mark.parametrize("path", ["../outside.md", "/etc/passwd", ".git/config", "notes.txt", "cards/../../x.md"])
def test_paths_outside_the_vaults_notes_are_refused(cfg, browser, path):
    _log_in(cfg, browser)
    assert browser.get("/api/note", params={"path": path}).status_code in {400, 404}
    body = {"path": path, "text": "x", "version": None}
    assert browser.put("/api/note", json=body, headers=SAFE).status_code == 400
    assert not (cfg.vault.parent / "outside.md").exists()


def test_a_new_note_can_be_written_but_not_over_an_existing_one_blindly(cfg, browser):
    _log_in(cfg, browser)
    body = {"path": "cards/idea.md", "text": "# Idea\n\nA kite that waters plants.\n", "version": None}
    assert browser.put("/api/note", json=body, headers=SAFE).status_code == 200
    assert browser.get("/api/notes", params={"q": "kite"}).json()["notes"][0]["path"] == "cards/idea.md"
    assert browser.put("/api/note", json=body, headers=SAFE).status_code == 409


def test_the_say_box_remembers_and_answers(cfg, browser):
    _log_in(cfg, browser)
    said = browser.post("/api/text", json={"text": "remember that the spare key is under the blue pot"}, headers=SAFE)
    assert said.status_code == 200
    asked = browser.post("/api/text", json={"text": "Where is the spare key?"}, headers=SAFE).json()
    assert "blue pot" in asked["reply"].lower()
    assert asked["matches"]


def test_devices_can_be_listed_paired_and_revoked_from_the_browser(cfg, browser):
    _log_in(cfg, browser)
    code = browser.post("/api/devices/code", headers=SAFE).json()["code"]
    with TestClient(browser.app, base_url="https://testserver") as phone:
        token = phone.post("/api/pair", json={"code": code, "device": "phone"}).json()["token"]
        listed = browser.get("/api/devices").json()["devices"]
        assert {d["name"] for d in listed} >= {"kitchen browser", "phone"}
        assert next(d for d in listed if d["name"] == "kitchen browser")["this"]
        assert browser.delete("/api/devices/phone", headers=SAFE).status_code == 200
        assert phone.get("/api/status", headers={"Authorization": f"Bearer {token}"}).status_code == 401


def test_a_code_from_the_browser_comes_with_the_fingerprint_to_compare(cfg, browser):
    _log_in(cfg, browser)
    shown = browser.post("/api/devices/code", headers=SAFE).json()
    cert, _ = ensure_cert(cfg.state_dir)
    assert shown["fingerprint"] == fingerprint(cert.read_text())


def _note(browser, path):
    return browser.get("/api/note", params={"path": path}).json()


def test_a_note_comes_with_its_fields_its_text_and_where_its_links_lead(cfg, browser):
    _log_in(cfg, browser)
    paella = _note(browser, _paella_path(browser))
    assert paella["meta"]["type"] == "event"
    assert paella["body"].startswith("# Rafael's paella")
    assert "---" not in paella["body"]
    rafael = next(link for link in paella["links"] if link["target"] == "Rafael")
    assert _note(browser, rafael["path"])["title"] == "Rafael"


def test_a_note_lists_the_notes_that_link_to_it(cfg, browser):
    _log_in(cfg, browser)
    path = _paella_path(browser)
    rafael = next(link for link in _note(browser, path)["links"] if link["target"] == "Rafael")
    backlinks = _note(browser, rafael["path"])["backlinks"]
    assert {"path": path, "title": "Rafael's paella"}.items() <= next(b for b in backlinks if b["path"] == path).items()


def test_a_link_to_a_note_that_doesnt_exist_yet_leads_nowhere(cfg, browser):
    _log_in(cfg, browser)
    text = "# Idea\n\nAsk [[Nobody Yet]] and [[Rafael|Rafa]] about it.\n"
    browser.put("/api/note", json={"path": "cards/idea.md", "text": text, "version": None}, headers=SAFE)
    links = {link["target"]: link["path"] for link in _note(browser, "cards/idea.md")["links"]}
    assert links["Nobody Yet"] is None
    assert links["Rafael"]
    assert "cards/idea.md" in {b["path"] for b in _note(browser, links["Rafael"])["backlinks"]}


def _put(browser, path, old, new):
    note = _note(browser, path)
    body = {"path": path, "text": note["text"].replace(old, new), "version": note["version"]}
    assert browser.put("/api/note", json=body, headers=SAFE).status_code == 200


def test_a_summary_left_behind_by_a_transcript_fix_is_flagged_and_can_be_rewritten(cfg, browser):
    _log_in(cfg, browser)
    browser.post("/api/text", json={"text": f"remember that {FRIEND} lent me her ladder"}, headers=SAFE)
    path = browser.get("/api/notes", params={"q": "ladder"}).json()["notes"][0]["path"]
    assert _note(browser, path)["stale"] is False
    _put(browser, path, "\n\nAnnabel lent me her ladder\n", "\n\nA tall ladder, borrowed.\n")  # your own summary
    _put(browser, path, f"> remember that {FRIEND}", f"> remember that {NEIGHBOR}")  # then the transcript is corrected
    note = _note(browser, path)
    assert note["stale"] is True
    assert "A tall ladder" in note["body"]
    stale = {"path": path, "version": "not-this-one"}
    assert browser.post("/api/resummarize", json=stale, headers=SAFE).status_code == 409
    r = browser.post("/api/resummarize", json={"path": path, "version": note["version"]}, headers=SAFE)
    assert r.status_code == 200
    note = _note(browser, path)
    assert note["stale"] is False
    assert f"{NEIGHBOR} lent me her ladder" in note["body"]


def test_about_me_opens_your_page_making_it_the_first_time(cfg, browser):
    _log_in(cfg, browser)
    first = browser.post("/api/me", headers=SAFE)
    assert first.status_code == 200
    page = _note(browser, first.json()["path"])
    assert page["title"] == "Me"
    assert page["meta"]["me"] is True
    assert browser.post("/api/me", headers=SAFE).json()["path"] == first.json()["path"]


def test_a_new_title_renames_the_page_and_its_old_versions_are_still_there(cfg, browser):
    _log_in(cfg, browser)
    new = {"path": "people/Alice.md", "text": "# Alice\n", "version": None}
    assert browser.put("/api/note", json=new, headers=SAFE).status_code == 200
    page = browser.get("/api/note", params={"path": "people/Alice.md"}).json()
    edit = {"path": page["path"], "text": "# Alice Reyes\n", "version": page["version"]}
    saved = browser.put("/api/note", json=edit, headers=SAFE).json()
    now = browser.get("/api/note", params={"path": saved["path"]}).json()
    assert (now["title"], now["version"]) == ("Alice Reyes", saved["version"])
    first = browser.get("/api/history", params={"path": saved["path"]}).json()["versions"][-1]
    old = browser.get("/api/note", params={"path": saved["path"], "version": first["sha"]}).json()
    assert old["text"] == "# Alice\n"
    back = browser.post("/api/restore", json={"path": saved["path"], "sha": first["sha"]}, headers=SAFE).json()
    assert back["path"] == "people/Alice.md"


def test_a_title_another_page_has_is_refused_with_the_reason(cfg, browser):
    _log_in(cfg, browser)
    for name in ("Alice", "Zoe"):
        new = {"path": f"people/{name}.md", "text": f"# {name}\n", "version": None}
        version = browser.put("/api/note", json=new, headers=SAFE).json()["version"]
    r = browser.put("/api/note", json={"path": "people/Zoe.md", "text": "# Alice\n", "version": version}, headers=SAFE)
    assert r.status_code == 409
    assert "Alice" in r.json()["detail"]


def test_an_edit_is_combined_with_a_change_made_meanwhile(cfg, browser):
    _log_in(cfg, browser)
    path = _paella_path(browser)
    opened = browser.get("/api/note", params={"path": path}).json()
    memory = browser.app.state.services.memory
    memory.edit_card(path, lambda card: card.with_answer("Who cooked?", "Grandpa.", "2026-05-01"), "answer")
    title = opened["title"]
    body = {
        "path": path,
        "text": opened["text"].replace(f"# {title}", f"# {title}!"),
        "version": opened["version"],
        "base": opened["text"],
    }
    saved = browser.put("/api/note", json=body, headers=SAFE).json()
    assert saved["combined"]
    now = browser.get("/api/note", params={"path": saved["path"]}).json()
    assert now["title"] == f"{title}!"
    assert "Grandpa." in now["text"]
