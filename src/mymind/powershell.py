"""PowerShell, for what Windows does only through it: values put into a script safely, and a script run whole."""

from __future__ import annotations

import base64


def literal(text: str) -> str:
    """A PowerShell string literal: single quotes take everything as it is, but a quote, which is doubled."""
    return "'" + text.replace("'", "''") + "'"


def command(script: str, *, interactive: bool = False) -> list[str]:
    """The command line that runs `script`. It goes encoded, so nothing in it is split or unquoted on the way
    (arguments after `-Command` are joined into the script as words)."""
    encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
    return ["powershell", "-NoProfile", *([] if interactive else ["-NonInteractive"]), "-EncodedCommand", encoded]
