"""OpenAI-compatible chat backend.

The public GPT baseline is requested only when ``OPENAI_API_KEY`` is present.
Point ``--base-url`` at a vLLM server (``http://127.0.0.1:8000/v1``) to score
the served model with the same client. A local server does not need a real key.
"""

from __future__ import annotations

import os


def _is_official_openai(base_url: str | None) -> bool:
    url = base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
    return "api.openai.com" in url


def openai_available(base_url: str | None) -> tuple[bool, str]:
    if _is_official_openai(base_url) and not os.environ.get("OPENAI_API_KEY"):
        return (
            False,
            "OPENAI_API_KEY is not set. The hosted baseline was not called and has no score.",
        )
    return True, ""


class OpenAIGenerator:
    def __init__(self, model: str, base_url: str | None, max_tokens: int):
        from openai import OpenAI

        url = base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        key = os.environ.get("OPENAI_API_KEY") or "EMPTY"
        self.client = OpenAI(api_key=key, base_url=url)
        self.model = model
        self.max_tokens = max_tokens
        self.base_url = url

    def generate(self, messages: list[dict]) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0,
            max_tokens=self.max_tokens,
        )
        content = response.choices[0].message.content
        return content or ""
