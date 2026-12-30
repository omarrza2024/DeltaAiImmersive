"""Groq LLM wrapper. Reads the key from Streamlit secrets or env var."""

from __future__ import annotations

import logging
import os
from typing import Callable

_log = logging.getLogger(__name__)

# Each model has its own daily limit on Groq. Reading what the user wants is an
# easy job, so it goes to the small model and leaves the large one for answers.
# If one is over its limit or fails, the other takes over.
ANSWER_MODELS = ("openai/gpt-oss-120b", "openai/gpt-oss-20b")
ROUTER_MODELS = ("openai/gpt-oss-20b", "openai/gpt-oss-120b")

ChatCompletion = Callable[..., str]  # (system, messages, *, json_mode, on_text) -> content


def get_api_key() -> str | None:
    """Streamlit secrets first (production/UI), env var second (tests, CLI)."""
    try:
        import streamlit as st

        return st.secrets.get("GROQ_API_KEY") or os.getenv("GROQ_API_KEY")
    except Exception:
        return os.getenv("GROQ_API_KEY")


def groq_chat_completion(
    system: str,
    messages: list[dict],
    *,
    json_mode: bool = False,
    on_text: Callable[[str], None] | None = None,
) -> str:
    """One chat completion. `on_text` receives the reply so far as it's written."""
    from groq import Groq

    api_key = get_api_key()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY not set")

    client = Groq(api_key=api_key, timeout=45, max_retries=0)
    kwargs: dict = {
        "messages": [{"role": "system", "content": system}, *messages],
        "temperature": 0 if json_mode else 0.2,
        "reasoning_effort": "low",
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    models = ROUTER_MODELS if json_mode else ANSWER_MODELS
    for i, model in enumerate(models):
        try:
            if on_text is None:
                response = client.chat.completions.create(model=model, **kwargs)
                text = response.choices[0].message.content or ""
            else:
                text = ""
                for chunk in client.chat.completions.create(model=model, stream=True, **kwargs):
                    piece = chunk.choices[0].delta.content if chunk.choices else None
                    if piece:
                        text += piece
                        on_text(text)
            if text.strip():
                return text
            raise RuntimeError("empty response")
        except Exception as exc:
            _log.warning("Groq %s failed: %s", model, type(exc).__name__)
            if i == len(models) - 1:
                raise
    raise RuntimeError("no model configured")
