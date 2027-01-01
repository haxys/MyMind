"""What someone may type or paste for a Hugging Face model, and the name Ollama knows it by."""

import pytest

from mymind.ollama import hugging_face_name, name_to_use

REPO = "unsloth/gemma-4-E4B-it-GGUF"


@pytest.mark.parametrize(
    ("typed", "name"),
    [
        (REPO, f"hf.co/{REPO}"),
        (f" {REPO}:Q8_0 ", f"hf.co/{REPO}:Q8_0"),
        (f"hf.co/{REPO}", f"hf.co/{REPO}"),
        (f"huggingface.co/{REPO}:Q4_K_M", f"hf.co/{REPO}:Q4_K_M"),
        (f"https://huggingface.co/{REPO}", f"hf.co/{REPO}"),
        (f"https://huggingface.co/{REPO}/tree/main", f"hf.co/{REPO}"),
        (f"https://huggingface.co/{REPO}?show_file_info=x.gguf", f"hf.co/{REPO}"),
        (f"https://huggingface.co/{REPO}/blob/main/gemma-Q8_0.gguf", f"hf.co/{REPO}:gemma-Q8_0.gguf"),
        (f"ollama run hf.co/{REPO}:Q8_0", f"hf.co/{REPO}:Q8_0"),
        ("gemma4:e4b", None),
        ("nomic-embed-text", None),
        ("", None),
        ("https://example.com/some/model", None),
        ("registry.ollama.ai/someone/model", None),
        ("../some/folder", None),
    ],
)
def test_a_hugging_face_model_is_known_however_its_written(typed, name):
    assert hugging_face_name(typed) == name


def test_a_model_that_is_there_already_is_used_by_the_name_it_has():
    assert name_to_use("someone/model", {"someone/model:latest"}) == "someone/model"  # from Ollama's own library
    assert name_to_use("someone/model", set()) == "hf.co/someone/model"
    assert name_to_use("gemma4:e4b", set()) == "gemma4:e4b"
