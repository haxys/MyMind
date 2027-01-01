"""Both command lines, driven through main() the way a person would use them."""

import json
import os
import re
import sys
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from conftest import listening_on
from mymind import cli
from mymind.client import cli as client_cli
from mymind.speech.audio import float_to_pcm16
from mymind.testdata.seed import FRIEND


@pytest.fixture
def state(tmp_path):
    return tmp_path / "state"


def run(capsys, *argv):
    code = cli.main([str(a) for a in argv])
    return code, capsys.readouterr()


def test_init_find_reindex_history(capsys, state, vault):
    code, out = run(capsys, "--state", state, "init", "--vault", vault)
    assert code == 0
    assert "fingerprint" in out.out
    assert (state / "config.toml").exists()

    code, out = run(capsys, "--state", state, "find", "Piranesi")
    assert code == 0
    assert "Piranesi" in out.out

    assert run(capsys, "--state", state, "reindex")[0] == 0
    assert run(capsys, "--state", state, "reindex", "--full")[0] == 0

    code, out = run(capsys, "--state", state, "history", "-n", "5")
    assert code == 0
    assert out.out.strip()  # init made the first commit


def test_find_with_filters_only(capsys, state, vault):
    run(capsys, "--state", state, "init", "--vault", vault)
    code, out = run(capsys, "--state", state, "find", "--person", FRIEND, "-n", "3")
    assert code == 0
    assert out.out.strip()


def test_pair_and_devices(capsys, state, vault):
    run(capsys, "--state", state, "init", "--vault", vault)
    code, out = run(capsys, "--state", state, "pair")
    assert code == 0
    assert "Pairing code:" in out.out
    code, out = run(capsys, "--state", state, "devices")
    assert code == 0
    assert run(capsys, "--state", state, "devices", "--revoke", "nobody")[0] == 1


def test_serve_refuses_without_init(capsys, state):
    code, out = run(capsys, "--state", state, "serve")
    assert code == 1
    assert "mymind init" in out.err


def test_seed_and_eval(capsys, state, tmp_path):
    dest = tmp_path / "seeded"
    assert run(capsys, "--state", state, "seed-test-vault", dest)[0] == 0
    code, out = run(capsys, "--state", state, "eval", "--vault", dest, "--keywords-only")
    assert "min_similarity" in out.out
    assert run(capsys, "--state", state, "eval", "--vault", dest, "--keywords-only", "--sweep")[1].out.count("\n") >= 8
    assert code == 0
    assert "top-1" in out.out
    assert "search: keywords only" in out.out


def test_the_simulated_year_is_seeded_and_asked_with_its_own_questions(capsys, state, tmp_path):
    dest = tmp_path / "year"
    assert run(capsys, "--state", state, "seed-test-vault", dest, "--year")[0] == 0
    code, out = run(capsys, "--state", state, "eval", "--vault", dest, "--keywords-only", "--year")
    assert code == 0
    assert re.search(r"^ALL +91 ", out.out, re.MULTILINE)


def test_seeding_over_a_vault_says_how_to_replace_it(capsys, state, tmp_path):
    dest = tmp_path / "seeded"
    run(capsys, "--state", state, "seed-test-vault", dest)
    code, out = run(capsys, "--state", state, "seed-test-vault", dest)
    assert code == 1
    assert "--force" in out.err
    assert run(capsys, "--state", state, "seed-test-vault", dest, "--force")[0] == 0


@pytest.fixture
def model_server():
    """A stand-in for Ollama with two models, "sure" (always answers) and "shy" (never does)."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            asked = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            known = asked["model"] in ("sure", "shy")
            sure = asked["model"] == "sure"
            reply = json.dumps({"ready": True, "found": sure, "answer": "It was Arrival.", "sources": [1]})
            body = json.dumps({"choices": [{"message": {"content": reply}}]}).encode()
            self.send_response(200 if known else 404)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1"
    server.shutdown()
    server.server_close()


def test_eval_compares_models_and_similarities_in_one_run(capsys, state, vault, model_server, tmp_path):
    run(capsys, "--state", state, "init", "--vault", vault)
    config = state / "config.toml"
    config.write_text(config.read_text().replace("http://localhost:11434/v1", model_server))
    queries = tmp_path / "queries.yaml"
    queries.write_text(
        f'now: 2026-12-19\nqueries:\n  - {{q: "What movie did I see with {FRIEND}?", expect: [a01], says: [Arrival]}}\n'
    )
    models = ["--model", "sure", "--model", "gone", "--model", "shy"]
    levels = ["--min-similarity", "0.5", "--min-similarity", "0.6"]
    args = ["--vault", vault, "--queries", queries, "--keywords-only", "--answers", *models, *levels]
    code, out = run(capsys, "--state", state, "eval", *args)
    lines = [ln.split()[:3] for ln in out.out.splitlines()]
    assert ["sure", "0.50", "1/1"] in lines
    assert ["sure", "0.60", "1/1"] in lines
    assert ["shy", "0.50", "0/1"] in lines
    assert "gone" in out.err  # the others are still compared, but it isn't passed over in silence
    assert code == 1


def test_eval_tries_only_the_similarities_given(capsys, state, vault):
    levels = ["--min-similarity", "0.45", "--min-similarity", "0.55"]
    _, out = run(capsys, "--state", state, "eval", "--vault", vault, "--keywords-only", *levels)
    assert [ln.split()[0] for ln in out.out.splitlines()[-2:]] == ["0.45", "0.55"]


def test_eval_answers_needs_a_model(capsys, state, vault):
    run(capsys, "--state", state, "init", "--vault", vault)
    config = state / "config.toml"
    config.write_text(config.read_text().replace('backend  = "openai"', 'backend  = "none"'))
    code, out = run(capsys, "--state", state, "eval", "--vault", vault, "--keywords-only", "--answers")
    assert code == 2
    assert "needs the language model" in out.err


def test_ask_answers_from_the_vault_and_shows_why(capsys, state, vault):
    run(capsys, "--state", state, "init", "--vault", vault)
    code, out = run(capsys, "--state", state, "ask", "--keywords-only", "--no-model", "Who made paella?")
    assert code == 0
    answer, *found = out.out.splitlines()
    assert "paella" in answer.lower()
    assert found[0].lstrip().startswith("1.")
    assert "paella" in found[0].lower()
    assert "[keywords]" in found[0]


def test_ask_says_when_nothing_matches(capsys, state, vault):
    run(capsys, "--state", state, "init", "--vault", vault)
    code, out = run(capsys, "--state", state, "ask", "--keywords-only", "--no-model", "What colour is the submarine?")
    assert code == 1
    assert out.out.splitlines()[0] == "I couldn't find anything about that."


def test_bench_parser_rules_only_baseline(capsys, state, vault):
    run(capsys, "--state", state, "init", "--vault", vault)
    code, out = run(capsys, "--state", state, "bench-parser", "--rules-only", "-v")
    assert code == 0
    assert "phrases only (no model)" in out.out
    assert "with mistakes" in out.out


def test_bench_parser_reports_a_model_it_cannot_reach(capsys, state, vault):
    run(capsys, "--state", state, "init", "--vault", vault)
    code, out = run(capsys, "--state", state, "bench-parser", "--base-url", "http://127.0.0.1:9/v1", "--model", "m")
    assert code == 1
    assert "not reachable" in out.out


# ---------------------------------------------------------------- client


@pytest.fixture
def client_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("MYMIND_CLIENT_DIR", str(tmp_path / "client"))
    monkeypatch.setitem(sys.modules, "keyring", None)  # never touch the real keychain; use the token file
    return tmp_path / "client"


def crun(capsys, *argv):
    code = client_cli.main([str(a) for a in argv])
    return code, capsys.readouterr()


def test_client_needs_pairing_first(capsys, client_dir):
    code, out = crun(capsys, "status")
    assert code == 1
    assert "not paired" in out.err


def test_client_toggle_without_running_client(capsys, client_dir):
    code, out = crun(capsys, "toggle")
    assert code == 1
    assert "isn't running" in out.err


def test_client_refuses_a_mismatched_fingerprint(capsys, client_dir, tls_server):
    url, cfg = tls_server
    from mymind.server.auth import Devices

    code = Devices(cfg.state_dir).new_code()
    rc, out = crun(capsys, "pair", url, code, "--fingerprint", "00" * 16)
    assert rc == 1
    assert "does NOT match" in out.err


def test_client_pair_status_send(capsys, client_dir, tls_server, tmp_path):
    url, cfg = tls_server
    from mymind.server.auth import Devices

    code = Devices(cfg.state_dir).new_code()
    rc, out = crun(capsys, "pair", url, code, "--name", "test-laptop", "--yes")
    assert rc == 0, out.err
    assert "as 'test-laptop'" in out.out

    rc, out = crun(capsys, "status")
    assert rc == 0
    assert "dummy" in out.out

    clip, reply = tmp_path / "clip.wav", tmp_path / "reply.wav"
    t = np.arange(16000) / 16000
    with wave.open(str(clip), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(float_to_pcm16(0.3 * np.sin(2 * np.pi * 220 * t)))
    rc, out = crun(capsys, "send", clip, "--save-reply", reply)
    assert rc == 0, out.err
    assert "transcript: remember that Sam recommended Piranesi" in out.out
    assert reply.exists()


SERVER_ONLY = ("cryptography", "fastapi", "uvicorn", "starlette", "dulwich", "watchdog")
CLIENT_ONLY_RUNNER = f"""
import sys
for name in {SERVER_ONLY!r} + ("keyring",):
    sys.modules[name] = None  # as on a client installed with only the `client` extra
from mymind.client.cli import main
sys.exit(main(sys.argv[1:]))
"""


def test_client_works_without_server_dependencies(client_dir, tls_server):
    import subprocess

    url, cfg = tls_server
    from mymind.server.auth import Devices

    code = Devices(cfg.state_dir).new_code()
    env = {**os.environ, "MYMIND_CLIENT_DIR": str(client_dir)}

    def client(*argv):
        return subprocess.run(  # noqa: S603 - our own interpreter and arguments
            [sys.executable, "-c", CLIENT_ONLY_RUNNER, *argv],
            check=False,
            capture_output=True,
            text=True,
            env=env,
            timeout=60,
        )

    paired = client("pair", url, code, "--name", "client-only", "--yes")
    assert paired.returncode == 0, paired.stderr
    status = client("status")
    assert status.returncode == 0, status.stderr
    assert "client-only" in status.stdout


def test_client_say_sends_text_through_the_same_pipeline(capsys, client_dir, tls_server):
    url, cfg = tls_server
    from mymind.server.auth import Devices

    assert crun(capsys, "pair", url, Devices(cfg.state_dir).new_code(), "--yes")[0] == 0
    rc, out = crun(capsys, "say", "remember", "that", "Sam recommended Piranesi")
    assert rc == 0, out.err
    assert out.out.strip() == "Saved: Sam recommended Piranesi."
    rc, out = crun(capsys, "say", "yes")
    assert out.out.strip() == "There's nothing to confirm."


def test_client_say_lists_the_ranked_matches_for_a_question(capsys, client_dir, tls_server):
    url, cfg = tls_server
    from mymind.server.auth import Devices

    crun(capsys, "pair", url, Devices(cfg.state_dir).new_code(), "--yes")
    rc, out = crun(capsys, "say", "Who made paella?")
    assert rc == 0, out.err
    answer, first, *_ = out.out.splitlines()
    assert "paella" in answer.lower()
    assert first.lstrip().startswith("1.")
    assert "paella" in first.lower()


def test_client_say_needs_pairing(capsys, client_dir):
    rc, out = crun(capsys, "say", "hello")
    assert rc == 1
    assert "not paired" in out.err


# ---------------------------------------------------------------- `mymind ask` and `mymind say`, wherever you are


@pytest.fixture
def elsewhere(tmp_path):
    """The state folder on a computer with no server (the test server's own is tmp_path/state)."""
    return tmp_path / "client-computer"


def _pair(capsys, url, cfg):
    from mymind.server.auth import Devices

    rc, out = crun(capsys, "pair", url, Devices(cfg.state_dir).new_code(), "--yes")
    assert rc == 0, out.err


def test_ask_on_a_paired_client_asks_the_server(capsys, elsewhere, client_dir, tls_server):
    _pair(capsys, *tls_server)
    code, out = run(capsys, "--state", elsewhere, "ask", "Who made paella?")  # no server on this computer
    assert code == 0, out.err
    answer, first, *_ = out.out.splitlines()
    assert "paella" in answer.lower()
    assert first.lstrip().startswith("1.")
    assert "paella" in first.lower()
    assert "search:" not in out.out  # this computer has no index of its own


def test_ask_on_a_client_never_saves_what_it_asks(capsys, elsewhere, client_dir, tls_server):
    _pair(capsys, *tls_server)
    notes = sorted(tls_server[1].vault.rglob("*.md"))
    run(capsys, "--state", elsewhere, "ask", "remember that the spare key is under the blue pot")
    assert sorted(tls_server[1].vault.rglob("*.md")) == notes


def test_ask_on_the_servers_computer_reads_its_own_vault(capsys, server, client_dir):
    state = listening_on(server)
    _pair(capsys, server.url, server.cfg)  # push-to-talk here is paired too
    code, out = run(capsys, "--state", state, "ask", "Who made paella?")
    assert code == 0, out.err
    assert "search: keywords only" in out.out  # how this computer's index searched


def test_ask_remote_asks_the_server_even_on_its_own_computer(capsys, server, client_dir):
    state = listening_on(server)
    _pair(capsys, server.url, server.cfg)
    code, out = run(capsys, "--state", state, "ask", "--remote", "Who made paella?")
    assert code == 0, out.err
    assert "paella" in out.out.lower()
    assert "search:" not in out.out


def test_ask_with_nothing_set_up_says_how_to_pair(capsys, elsewhere, client_dir):
    code, out = run(capsys, "--state", elsewhere, "ask", "Who made paella?")
    assert code == 1
    assert "not paired" in out.err


def test_ask_local_needs_a_server_on_this_computer(capsys, elsewhere, client_dir):
    code, out = run(capsys, "--state", elsewhere, "ask", "--local", "Who made paella?")
    assert code == 1
    assert "no MyMind server is set up on this computer" in out.err


def test_ask_says_when_the_server_cant_be_reached(capsys, elsewhere, client_dir, server):
    _pair(capsys, server.url, server.cfg)
    server.stop()
    code, out = run(capsys, "--state", elsewhere, "ask", "Who made paella?")
    assert code == 1
    assert "can't reach the server" in out.err


def test_say_on_a_paired_client_holds_one_conversation(capsys, elsewhere, client_dir, tls_server):
    _pair(capsys, *tls_server)
    code, out = run(capsys, "--state", elsewhere, "say", "remember", "that", "Sam recommended Piranesi")
    assert code == 0, out.err
    assert out.out.strip() == "Saved: Sam recommended Piranesi."
    code, out = run(capsys, "--state", elsewhere, "say", "undo")
    assert code == 0, out.err
    assert "Piranesi" in out.out  # the server remembers what this device said last


def test_say_on_the_servers_computer_pairs_itself_with_the_running_server(capsys, server, client_dir):
    state = listening_on(server)  # and push-to-talk here isn't paired yet
    code, out = run(capsys, "--state", state, "say", "remember that Sam recommended Piranesi")
    assert code == 0, out.err
    assert out.out.strip() == "Saved: Sam recommended Piranesi."


def test_say_on_the_servers_computer_says_when_the_server_isnt_running(capsys, server, client_dir):
    state = listening_on(server)
    server.stop()
    code, out = run(capsys, "--state", state, "say", "hello")
    assert code == 1
    assert "isn't running" in out.err


def test_say_with_nothing_set_up_says_how_to_pair(capsys, elsewhere, client_dir):
    code, out = run(capsys, "--state", elsewhere, "say", "hello")
    assert code == 1
    assert "not paired" in out.err


def test_client_say_says_when_the_server_cant_be_reached(capsys, client_dir, server):
    _pair(capsys, server.url, server.cfg)
    server.stop()
    rc, out = crun(capsys, "say", "hello")
    assert rc == 1
    assert "can't reach the server" in out.err


@pytest.mark.skipif(sys.platform == "win32", reason="Ctrl-C is a signal on macOS and Linux")
def test_ctrl_c_stops_a_command_with_a_word_not_a_traceback(tmp_path):
    import signal
    import subprocess

    env = {**os.environ, "MYMIND_CLIENT_DIR": str(tmp_path / "client"), "PYTHONUNBUFFERED": "1"}
    setup = subprocess.Popen(  # noqa: S603 - our own interpreter and arguments
        [sys.executable, "-m", "mymind.cli", "--state", str(tmp_path / "state"), "setup"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    assert setup.stdout is not None
    while "Choose" not in setup.stdout.readline() + setup.stdout.read(6):  # the prompt has no newline
        pass
    setup.send_signal(signal.SIGINT)
    _, err = setup.communicate(timeout=30)
    assert setup.returncode == 130
    assert "Traceback" not in err
    assert "stopped" in err.lower()


def test_translate_replies_wont_replace_a_reply_file_already_there(capsys, state, vault):
    run(capsys, "--state", state, "init", "--vault", vault)
    (state / "replies").mkdir()
    (state / "replies" / "de.yaml").write_text("checked: by a person\n", encoding="utf-8")
    code, out = run(capsys, "--state", state, "translate-replies", "de")
    assert code == 1
    assert "--force" in out.err
    assert (state / "replies" / "de.yaml").read_text(encoding="utf-8") == "checked: by a person\n"


def test_translate_replies_without_a_model_says_so(capsys, state, vault):
    run(capsys, "--state", state, "init", "--vault", vault)
    code, out = run(capsys, "--state", state, "translate-replies", "de", "--base-url", "http://127.0.0.1:9/v1")
    assert code == 1
    assert "No draft" in out.err
    assert not (state / "replies" / "de.yaml").exists()


def test_bench_questions_reports_a_model_it_cannot_reach(capsys, state, vault):
    run(capsys, "--state", state, "init", "--vault", vault)
    code, out = run(capsys, "--state", state, "bench-questions", "--base-url", "http://127.0.0.1:9/v1", "--model", "m")
    assert code == 1
    assert "no answer" in out.out
