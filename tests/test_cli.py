"""Both command lines, driven through main() the way a person would use them."""

import os
import sys
import wave

import numpy as np
import pytest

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


def test_seeding_over_a_vault_says_how_to_replace_it(capsys, state, tmp_path):
    dest = tmp_path / "seeded"
    run(capsys, "--state", state, "seed-test-vault", dest)
    code, out = run(capsys, "--state", state, "seed-test-vault", dest)
    assert code == 1
    assert "--force" in out.err
    assert run(capsys, "--state", state, "seed-test-vault", dest, "--force")[0] == 0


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
