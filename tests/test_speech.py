import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from mymind.config import SttConfig, installed_stt
from mymind.speech.extras import installed
from mymind.speech.stt import hint_prompt, make_stt, mlx_repo


def test_a_missing_speech_package_says_how_to_install_it():
    with pytest.raises(RuntimeError) as e, installed("stt-example"):
        import mymind_package_that_is_not_installed  # noqa: F401 - the missing package

    assert "mymind_package_that_is_not_installed isn't installed" in str(e.value)
    assert "uv sync --inexact --extra server --extra stt-example" in str(e.value)  # adds it, removes nothing


def test_mlx_uses_the_english_model_when_that_is_the_one_set():
    assert mlx_repo("small.en") == "mlx-community/whisper-small.en-mlx"
    assert mlx_repo("small") == "mlx-community/whisper-small-mlx"
    assert mlx_repo("someone/whisper-tuned") == "someone/whisper-tuned"


def test_whisper_is_given_the_likeliest_names_nearest_the_speech():
    prompt = hint_prompt(["Zanele", "Bongani", "Priya"])
    assert prompt is not None
    assert prompt.index("Priya") < prompt.index("Bongani") < prompt.index("Zanele")


def test_when_there_are_too_many_names_the_likeliest_are_kept():
    prompt = hint_prompt([f"Somebody Longname {i}" for i in range(200)])
    assert prompt is not None
    assert "Somebody Longname 0." in prompt
    assert "Longname 150" not in prompt
    assert len(prompt) < 550  # Whisper reads only the last 223 tokens, and drops the rest from the front


def test_no_names_no_prompt():
    assert hint_prompt([]) is None


@pytest.fixture
def parakeet(monkeypatch):
    """Stands in for the parakeet-mlx package, which is for Apple Silicon: hears a name only if told to expect it."""

    def from_pretrained(repo):
        def generate(mel, decoding_config):
            names = decoding_config.get("names", {})
            return [
                SimpleNamespace(text=f" {repo.split('/')[-1]}: {'Zanele' if 'Zanele' in names else 'Sanelle'} called.")
            ]

        return SimpleNamespace(preprocessor_config=None, vocabulary=[], parameters=dict, generate=generate)

    package = ModuleType("parakeet_mlx")
    package.from_pretrained = from_pretrained
    package.DecodingConfig = lambda decoding=None: decoding or {}
    package.Beam = lambda booster, duration_reward: {"names": booster}
    package.boost = SimpleNamespace(words=dict, lift=lambda words, vocabulary: words)
    audio = ModuleType("parakeet_mlx.audio")
    audio.get_logmel = lambda samples, config: samples
    core = ModuleType("mlx.core")
    core.array, core.eval = np.asarray, lambda *_: None
    mlx = ModuleType("mlx")
    mlx.core = core
    for name, module in {"parakeet_mlx": package, "parakeet_mlx.audio": audio, "mlx": mlx, "mlx.core": core}.items():
        monkeypatch.setitem(sys.modules, name, module)


SPEECH = np.full(16000, 0.1, dtype=np.float32)


def test_parakeet_is_told_the_names_too(parakeet):
    stt = make_stt(SttConfig(backend="parakeet"))
    assert "Sanelle called." in stt.transcribe(SPEECH)
    assert "Zanele called." in stt.transcribe(SPEECH, ["Bongani", "Zanele"])
    assert "Sanelle called." in stt.transcribe(SPEECH, ["Bongani"])  # names can change between one and the next


def test_parakeet_uses_its_own_model_when_a_whisper_size_is_set(parakeet):
    assert "parakeet-tdt-0.6b-v3:" in make_stt(SttConfig(backend="parakeet", model="small.en")).transcribe(SPEECH)
    assert "tuned:" in make_stt(SttConfig(backend="parakeet", model="someone/tuned")).transcribe(SPEECH)


def test_parakeet_is_never_chosen_over_an_installed_whisper():
    assert installed_stt(lambda module: module in ("parakeet_mlx", "mlx_whisper")) == "mlx"
