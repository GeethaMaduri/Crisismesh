"""Minimal language-model client layer.

Only the standard library is used, so nothing extra needs installing.
Any provider that offers an OpenAI-compatible /chat/completions endpoint works.
Never put an API key in code or in Git: read it from an environment variable.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Protocol


class ChatClient(Protocol):
    def complete(self, system: str, user: str) -> str: ...


def extract_json(text: str) -> dict:
    """Pull one JSON object out of a model reply (handles code fences and chatter)."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object found in the reply")
    data = json.loads(text[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("reply JSON is not an object")
    return data


class OpenAICompatClient:
    """Talks to any OpenAI-compatible chat endpoint over HTTPS."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float = 0.0,
        timeout: float = 90.0,
        max_retries: int = 3,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        self.max_retries = max_retries

    def complete(self, system: str, user: str) -> str:
        body = json.dumps(
            {
                "model": self.model,
                "temperature": self.temperature,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
        )
        last: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.load(resp)
                return data["choices"][0]["message"]["content"] or ""
            except urllib.error.HTTPError as e:
                last = e
                if e.code not in (429, 500, 502, 503, 504) or attempt == self.max_retries:
                    raise RuntimeError(f"LLM request failed: HTTP {e.code} {e.reason}") from e
            except (urllib.error.URLError, TimeoutError) as e:
                last = e
                if attempt == self.max_retries:
                    raise RuntimeError(f"LLM request failed: {e}") from e
            time.sleep(2**attempt)
        raise RuntimeError(f"LLM request failed: {last}")


class CachedClient:
    """Disk cache keyed by (model tag, system, user): reruns are free and identical."""

    def __init__(self, inner: ChatClient, cache_dir: str | Path, tag: str = ""):
        self.inner = inner
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.tag = tag
        self.hits = 0
        self.misses = 0

    def complete(self, system: str, user: str) -> str:
        key = hashlib.sha256(json.dumps([self.tag, system, user]).encode("utf-8")).hexdigest()
        path = self.dir / f"{key}.json"
        if path.exists():
            self.hits += 1
            return json.loads(path.read_text(encoding="utf-8"))["reply"]
        self.misses += 1
        reply = self.inner.complete(system, user)
        path.write_text(json.dumps({"reply": reply}), encoding="utf-8")
        return reply


class MockClient:
    """For tests: replies from a list (cycling) or a function of (system, user)."""

    def __init__(self, replies: list[str] | Callable[[str, str], str]):
        self.replies = replies
        self.prompts: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> str:
        self.prompts.append((system, user))
        if callable(self.replies):
            return self.replies(system, user)
        return self.replies[(len(self.prompts) - 1) % len(self.replies)]
