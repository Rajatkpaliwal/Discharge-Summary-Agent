from __future__ import annotations

import json
import os
from typing import Any

from groq import Groq
from langchain_core.messages import BaseMessage

from dotenv import load_dotenv

class GroqJsonClient:
    """Small Groq adapter that keeps prompts JSON-first and failures explicit."""

    def __init__(self, model: str = "llama-3.3-70b-versatile") -> None:
        if load_dotenv is not None:
            load_dotenv()
        else:
            _load_dotenv_fallback()
        self.model = os.getenv("GROQ_MODEL", model)
        api_key = os.getenv("GROQ_API_KEY")
        self.enabled = bool(api_key)
        self.client = Groq(api_key=api_key) if api_key else None

    def invoke_json(self, messages: list[BaseMessage]) -> dict[str, Any]:
        if not self.enabled or self.client is None:
            raise RuntimeError("GROQ_API_KEY is not set; LLM extraction is unavailable.")
        completion = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": m.type if m.type != "human" else "user", "content": str(m.content)} for m in messages],
            temperature=0,
            response_format={"type": "json_object"},
        )
        content = completion.choices[0].message.content or "{}"
        return json.loads(content)

    def invoke_text(self, messages: list[BaseMessage]) -> str:
        if not self.enabled or self.client is None:
            raise RuntimeError("GROQ_API_KEY is not set; LLM drafting is unavailable.")
        completion = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": m.type if m.type != "human" else "user", "content": str(m.content)} for m in messages],
            temperature=0,
        )
        return completion.choices[0].message.content or ""


def _load_dotenv_fallback() -> None:
    """Tiny .env loader so GROQ_API_KEY works even before python-dotenv is installed."""
    env_path = os.path.join(os.getcwd(), ".env")
    if not os.path.exists(env_path):
        return
    with open(env_path, "r", encoding="utf-8") as env_file:
        for raw_line in env_file:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value