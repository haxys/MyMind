"""The local language model, reached through any OpenAI-compatible server (Ollama, LM Studio, llama.cpp, mlx-lm).

Since the backend is just a URL, the model can later move to another machine by changing one line of config.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any, Protocol

import httpx

from ..config import LlmConfig


class LlmError(Exception):
    """The model couldn't answer: not running, timed out, or replied with something that isn't the JSON asked for."""


MAX_TOKENS = 400  # of a reply
# Gemma 4 on Ollama can write blank lines after a value until it runs out of tokens (ollama/ollama#18567). JSON never
# needs one: a line break within a text is written as \n.
BLANK_LINES = "\n\n\n\n"


def server_said(r: httpx.Response) -> str:
    """Why a model server refused a request: its own words, if it gave any."""
    try:
        error = r.json()["error"]
        return str(error["message"] if isinstance(error, dict) else error)
    except (KeyError, TypeError, ValueError):
        return f"{r.status_code} {r.reason_phrase}"


class LlmClient(Protocol):
    name: str
    context_tokens: int  # how much it can read and write at once

    def complete_json(self, system: str, user: str, schema: dict[str, Any], temperature: float = 0.0) -> dict[str, Any]:
        """`temperature`: 0 answers the same way every time; higher words it more freely."""
        ...


class OpenAICompatClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_s: float = 30.0,
        max_tokens: int = MAX_TOKENS,
        context_tokens: int = LlmConfig.context_tokens,
    ):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.name = model
        self.timeout_s = timeout_s
        self.max_tokens = max_tokens
        self.context_tokens = context_tokens

    def complete_json(self, system: str, user: str, schema: dict[str, Any], temperature: float = 0.0) -> dict[str, Any]:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": temperature,
            "max_tokens": self.max_tokens,
            "stop": [BLANK_LINES],
            "reasoning_effort": "none",  # a thinking model would spend max_tokens thinking and answer nothing
            "response_format": {"type": "json_schema", "json_schema": {"name": "reply", "schema": schema}},
        }
        try:
            r = httpx.post(self.url, json=body, timeout=self.timeout_s)
            r.raise_for_status()
            choice = r.json()["choices"][0]
            content = choice["message"]["content"]
            if not content:
                raise LlmError(f"{self.model}: empty answer (finish_reason: {choice.get('finish_reason')})")
            data = _read(content)
        except httpx.ReadTimeout as e:
            raise LlmError(f"{self.model}: no answer within {self.timeout_s:g} s") from e
        except httpx.TransportError as e:
            raise LlmError(f"{self.model}: not reachable at {self.url} ({e})") from e
        except httpx.HTTPStatusError as e:
            raise LlmError(f"{self.model}: {server_said(e.response)}") from e
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as e:
            raise LlmError(f"{self.model}: {e}") from e
        if not isinstance(data, dict):
            raise LlmError(f"{self.model}: expected a JSON object, got {type(data).__name__}")
        return data


def _read(content: str) -> Any:
    """The JSON in a reply. One that stopped between two values is read as far as it got."""
    try:
        return json.loads(content)
    except ValueError:
        return json.loads(content.rstrip().removesuffix(",") + "}")


WHO = """The person you are helping is {you}. In their words, "I", "me" and "my" are {you}; where their notes say {you},
that is the person you are helping, not someone else. Speak to them as "you". Anyone else named is someone else.

"""


class KnowsYou:
    """A model that is told who it's helping in every request, whatever the request is for."""

    def __init__(self, llm: LlmClient, you: Callable[[], str | None]):
        """`you`: your name now (your page can be renamed while running); None if it isn't known."""
        self.llm = llm
        self.name = llm.name
        self.context_tokens = llm.context_tokens
        self.you = you

    def complete_json(self, system: str, user: str, schema: dict[str, Any], temperature: float = 0.0) -> dict[str, Any]:
        you = self.you()
        return self.llm.complete_json(f"{WHO.format(you=you) if you else ''}{system}", user, schema, temperature)


READY = {"type": "object", "properties": {"ready": {"type": "boolean"}}, "required": ["ready"]}


def check(llm: LlmClient) -> None:
    """Ask the model for something trivial, so it's loaded and known to answer in the form asked for. Raises LlmError
    if it doesn't."""
    reply = llm.complete_json('Reply with the JSON object {"ready": true}.', "ready?", READY)
    if not isinstance(reply.get("ready"), bool):
        raise LlmError(f"{llm.name}: it doesn't reply in the form MyMind asks for")


def make_llm(cfg: LlmConfig) -> LlmClient | None:
    """The configured model client, or None for rules only."""
    if cfg.backend == "none":
        return None
    if cfg.backend == "openai":
        return OpenAICompatClient(cfg.base_url, cfg.model, timeout_s=cfg.timeout_s, context_tokens=cfg.context_tokens)
    raise ValueError(f"unknown llm backend {cfg.backend!r}; choose openai or none")
