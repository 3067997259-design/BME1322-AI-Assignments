"""Zero-dependency OpenAI-compatible chat completions client + offline mock client."""

from __future__ import annotations

import json
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol

from .config import LLMConfig

JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


@dataclass
class LLMUsage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    elapsed_sec: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def add(self, prompt_t: int, comp_t: int, dt: float) -> None:
        with self._lock:
            self.calls += 1
            self.prompt_tokens += int(prompt_t)
            self.completion_tokens += int(comp_t)
            self.elapsed_sec += float(dt)

    def to_dict(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "elapsed_sec": round(self.elapsed_sec, 3),
        }


@dataclass
class ChatResult:
    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    elapsed_sec: float = 0.0
    model: str = ""


class LLMClientProtocol(Protocol):
    usage: LLMUsage

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int = 900,
        json_mode: bool = False,
    ) -> ChatResult: ...


def parse_json_object(text: str) -> dict[str, Any] | None:
    """Robustly extract a JSON object from raw LLM text or fenced code blocks."""
    raw = text.strip()
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    m = JSON_FENCE_RE.search(raw)
    if m:
        try:
            parsed = json.loads(m.group(1))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    # Fallback: locate outermost {...}
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            parsed = json.loads(raw[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return None


class OpenAICompatClient:
    """Minimal standard-library client for any OpenAI-compatible /chat/completions API."""

    def __init__(self, config: LLMConfig) -> None:
        if not config.api_key:
            raise ValueError(
                "OPENAI_API_KEY is missing. Copy Projects/.env.example to Projects/.env "
                "and configure OPENAI_API_KEY, OPENAI_BASE_URL, and OPENAI_MODEL."
            )
        self.config = config
        self.usage = LLMUsage()

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int = 900,
        json_mode: bool = False,
    ) -> ChatResult:
        url = f"{self.config.base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature if temperature is None else temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if self.config.disable_thinking and "deepseek" in self.config.base_url.lower():
            payload["thinking"] = {"type": "disabled"}

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.config.api_key}",
            "User-Agent": "BME1322-CourseBook-VerifyAgent/0.1",
        }

        last_err: Exception | None = None
        for attempt in range(self.config.max_retries):
            t0 = time.perf_counter()
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.config.timeout_sec) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                dt = time.perf_counter() - t0
                choice = body["choices"][0]
                msg = choice.get("message", {})
                content = (msg.get("content") or "").strip()
                usage_obj = body.get("usage") or {}
                pt = int(usage_obj.get("prompt_tokens", 0))
                ct = int(usage_obj.get("completion_tokens", 0))
                self.usage.add(pt, ct, dt)
                # Guard against reasoning-model truncation exhausting max_tokens before emitting content
                if not content and choice.get("finish_reason") == "length" and payload["max_tokens"] < 2400:
                    payload["max_tokens"] = 2400
                    continue
                return ChatResult(
                    content=content,
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    elapsed_sec=dt,
                    model=str(body.get("model", self.config.model)),
                )
            except urllib.error.HTTPError as exc:
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="ignore")[:400]
                except Exception:  # noqa: BLE001
                    pass
                # Auto-strip provider-specific optional fields on HTTP 400
                if exc.code == 400 and "thinking" in payload:
                    payload.pop("thinking", None)
                    last_err = RuntimeError(f"HTTP {exc.code}: {err_body}")
                    continue
                if json_mode and exc.code == 400 and "response_format" in payload:
                    payload.pop("response_format", None)
                    last_err = RuntimeError(f"HTTP {exc.code}: {err_body}")
                    continue
                last_err = RuntimeError(f"HTTP {exc.code} from {self.config.base_url}: {err_body}")
                if exc.code in {401, 403, 404}:
                    raise last_err from exc
            except Exception as exc:  # noqa: BLE001
                last_err = exc

            backoff = min(2.0 ** attempt, 8.0)
            time.sleep(backoff)

        raise RuntimeError(f"LLM API request failed after {self.config.max_retries} retries: {last_err}")


@dataclass
class OfflineMockLLMClient:
    """Deterministic scripted LLM client for zero-cost offline unit testing."""

    responses: list[str] = field(default_factory=list)
    usage: LLMUsage = field(default_factory=LLMUsage)
    _idx: int = 0

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int = 900,
        json_mode: bool = False,
    ) -> ChatResult:
        if self._idx < len(self.responses):
            out = self.responses[self._idx]
            self._idx += 1
        else:
            out = json.dumps({"verdict": "abstain", "reason": "mock default abstain"}, ensure_ascii=False)
        self.usage.add(100, 40, 0.001)
        return ChatResult(content=out, prompt_tokens=100, completion_tokens=40, elapsed_sec=0.001, model="offline-mock")
