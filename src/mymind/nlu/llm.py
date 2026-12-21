"""The local language model, reached through any OpenAI-compatible server (Ollama, LM Studio, llama.cpp, mlx-lm).

Since the backend is just a URL, the model can later move to another machine by changing one line of config.
"""

from __future__ import annotations

import json
from typing import Any, Protocol

import httpx

from ..config import LlmConfig


class LlmError(Exception):
    """The model couldn't answer: not running, timed out, or replied with something that isn't the JSON asked for."""


class LlmClient(Protocol):
    name: str

    def complete_json(self, system: str, user: str, schema: dict[str, Any], temperature: float = 0.0) -> dict[str, Any]:
        """`temperature`: 0 answers the same way every time; higher words it more freely."""
        ...


class OpenAICompatClient:
    def __init__(self, base_url: str, model: str, timeout_s: float = 10.0, max_tokens: int = 200):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.name = model
        self.timeout_s = timeout_s
        self.max_tokens = max_tokens

    def complete_json(self, system: str, user: str, schema: dict[str, Any], temperature: float = 0.0) -> dict[str, Any]:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": temperature,
            "max_tokens": self.max_tokens,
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
            data = json.loads(content)
        except httpx.TransportError as e:
            raise LlmError(f"{self.model}: not reachable at {self.url} ({e})") from e
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as e:
            raise LlmError(f"{self.model}: {e}") from e
        if not isinstance(data, dict):
            raise LlmError(f"{self.model}: expected a JSON object, got {type(data).__name__}")
        return data


def check(llm: LlmClient) -> None:
    """Ask the model for something trivial, so it's loaded and known to answer. Raises LlmError if it doesn't."""
    llm.complete_json("Reply with an empty JSON object.", "ready?", {"type": "object"})


def make_llm(cfg: LlmConfig) -> LlmClient | None:
    """The configured model client, or None for rules only."""
    if cfg.backend == "none":
        return None
    if cfg.backend == "openai":
        return OpenAICompatClient(cfg.base_url, cfg.model, timeout_s=cfg.timeout_s)
    raise ValueError(f"unknown llm backend {cfg.backend!r}; choose openai or none")
