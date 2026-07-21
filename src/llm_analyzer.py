"""
src/llm_analyzer.py

Requirement addressed (PDF, "Program Development"):
    "Choose a suitable LLM for code comprehension and knowledge extraction."
    "Utilize libraries such as Langchain or LlamaIndex to facilitate
     interaction between the code and the LLM."

Uses LangChain's ChatOpenAI as the LLM client (swap-friendly: see
`_build_llm` — replacing this one function lets you point at Anthropic,
a local Ollama model, etc. without touching the rest of the pipeline).
"""
from __future__ import annotations

import json
import logging

from langchain_openai import ChatOpenAI

from config import Settings
from src.chunker import Batch
from src.prompts import build_map_prompt, build_reduce_prompt

logger = logging.getLogger(__name__)


class LLMAnalyzer:
    def __init__(self, settings: Settings):
        self._settings = settings
        self._llm = self._build_llm(settings)
        self._map_chain = build_map_prompt() | self._llm
        self._reduce_chain = build_reduce_prompt() | self._llm

    @staticmethod
    def _build_llm(settings: Settings) -> ChatOpenAI:
        if not settings.openai_api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Copy .env.example to .env and "
                "add your key, or export it in your shell."
            )
        return ChatOpenAI(
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            api_key=settings.openai_api_key,
        )

    def analyze_batch(self, batch: Batch) -> dict:
        """MAP step: one LLM call per token-budgeted batch of classes."""
        batch_text = "\n\n".join(card.text for card in batch.cards)
        response = self._map_chain.invoke({"class_batch_text": batch_text})
        return _parse_json_response(response.content, context="map batch")

    def synthesize_overview(self, class_summaries: list[dict]) -> dict:
        """REDUCE step: one LLM call over all per-class summaries."""
        summaries_text = "\n".join(
            f"- {c['class_name']}: {c['description']}" for c in class_summaries
        )
        response = self._reduce_chain.invoke({"class_summaries_text": summaries_text})
        return _parse_json_response(response.content, context="reduce overview")


def _parse_json_response(raw: str, context: str) -> dict:
    """LLMs occasionally wrap JSON in markdown fences despite instructions
    not to — strip those defensively before parsing, then fail loudly
    (rather than silently returning partial data) if it's still not valid
    JSON, per the "consistent and machine-readable" requirement."""
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        logger.error("Failed to parse LLM JSON output for %s: %s", context, raw[:500])
        raise ValueError(f"LLM did not return valid JSON for {context}") from exc
