"""Configuration and .env loader for CourseBook-VerifyAgent.

Never logs or prints API secrets.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECTS_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJECTS_DIR.parent
DEFAULT_EVAL_PATH = PROJECTS_DIR / "data" / "eval_questions.jsonl"
DEFAULT_RESULTS_DIR = PROJECTS_DIR / "results"
DEFAULT_FIGURES_DIR = PROJECTS_DIR / "figures"


def load_dotenv(env_path: Path | None = None) -> None:
    """Load key=value pairs from Projects/.env without overriding existing env vars."""
    target = env_path or (PROJECTS_DIR / ".env")
    if not target.is_file():
        return
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


def resolve_handbook_dir(explicit: str | Path | None = None) -> Path:
    """Locate the local BME1322-2026F-ShanghaiTech handbook repository."""
    load_dotenv()
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    env_dir = os.environ.get("HANDBOOK_DIR")
    if env_dir:
        p = Path(env_dir)
        candidates.append(p if p.is_absolute() else (PROJECTS_DIR / p).resolve())
    candidates.extend(
        [
            PROJECTS_DIR / "data" / "raw_handbook",
            REPO_ROOT.parent / "BME1322-2026F-ShanghaiTech",
            REPO_ROOT / "BME1322-2026F-ShanghaiTech",
        ]
    )
    for cand in candidates:
        if (cand / "chapters").is_dir():
            return cand.resolve()
    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Could not find BME1322 course handbook directory containing 'chapters/'. "
        f"Searched: {searched}. See Projects/data.md for setup instructions."
    )


@dataclass(frozen=True)
class LLMConfig:
    api_key: str
    base_url: str
    model: str
    temperature: float = 0.0
    timeout_sec: float = 60.0
    max_retries: int = 3
    disable_thinking: bool = True

    @classmethod
    def from_env(
        cls,
        model_override: str | None = None,
        base_url_override: str | None = None,
        temperature: float = 0.0,
    ) -> "LLMConfig":
        load_dotenv()
        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        base_url = (
            base_url_override
            or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        ).strip().rstrip("/")
        model = (
            model_override or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        ).strip()
        disable_thinking_raw = os.environ.get("OPENAI_DISABLE_THINKING", "true").strip().lower()
        disable_thinking = disable_thinking_raw not in {"0", "false", "no", "off"}
        return cls(
            api_key=api_key,
            base_url=base_url,
            model=model,
            temperature=temperature,
            disable_thinking=disable_thinking,
        )
