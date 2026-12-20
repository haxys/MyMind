import pytest

from mymind.speech.extras import installed


def test_a_missing_speech_package_says_how_to_install_it():
    with pytest.raises(RuntimeError) as e, installed("stt-example"):
        import mymind_package_that_is_not_installed  # noqa: F401 - the missing package

    assert "mymind_package_that_is_not_installed isn't installed" in str(e.value)
    assert "uv sync --inexact --extra server --extra stt-example" in str(e.value)  # adds it, removes nothing
