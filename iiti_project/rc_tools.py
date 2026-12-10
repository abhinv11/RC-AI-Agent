"""Thin Claude wrapper (official Anthropic SDK). Claude routes, extracts inputs, answers
code questions and writes a short narrative; it never computes design numbers.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Type, TypeVar

from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()

MODEL = os.getenv("ANTHROPIC_MODEL", "claude-opus-5-5")
_BETAS = ["server-side-fallback-2026-07-01"]
T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    pass


class ClaudeLLM:
    def __init__(self, model: str = MODEL):
        self.model = model
        self._client = None

    @property
    def client(self):
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic()
        return self._client

    def structured(self, system: str, messages: List[Dict[str, str]], schema: Type[T], effort: str = "low") -> T:
        resp = self.client.beta.messages.parse(
            model=self.model,
            max_tokens=4096,
            system=system,
            messages=messages,
            output_format=schema,
            output_config={"effort": effort},
            betas=_BETAS,
            fallbacks="default",
        )
        if resp.stop_reason == "refusal" or resp.parsed_output is None:
            raise LLMError(f"Claude returned no structured output (stop_reason={resp.stop_reason}).")
        return resp.parsed_output

    def text(self, system: str, messages: List[Dict[str, str]], effort: str = "medium", max_tokens: int = 8000) -> str:
        resp = self.client.beta.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=messages,
            output_config={"effort": effort},
            betas=_BETAS,
            fallbacks="default",
        )
        if resp.stop_reason == "refusal":
            raise LLMError("Claude declined this request.")
        return "".join(b.text for b in resp.content if b.type == "text").strip()


_llm: Optional[ClaudeLLM] = None


def get_llm():
    global _llm
    if _llm is None:
        _llm = ClaudeLLM()
    return _llm


def set_llm(llm) -> None:
    """Swap the LLM (used by tests to inject a fake)."""
    global _llm
    _llm = llm
