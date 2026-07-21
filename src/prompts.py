"""
src/prompts.py

Two prompts implementing a map-reduce pattern over the codebase:

  MAP:    one call per token-budgeted batch of classes -> per-class
          description + complexity commentary (structured JSON).
  REDUCE: one final call over all the (small) per-class summaries ->
          project-level overview (structured JSON).

Both prompts force strict JSON output so the pipeline can parse LLM
output deterministically (requirement: "machine-readable" output).
"""
from langchain_core.prompts import ChatPromptTemplate

MAP_SYSTEM_PROMPT = """You are a senior software engineer performing code \
comprehension for automated documentation. You will be given structural \
facts about one or more Java classes (signatures, fields, and excerpts of \
non-trivial method bodies) that were extracted by static analysis — treat \
them as ground truth, do not contradict them.

For EACH class provided, produce:
  - "description": 1-3 sentences on the class's responsibility and role \
in the application (be specific: what domain concept or layer, e.g. \
"REST controller for film catalog endpoints", not generic filler).
  - "method_descriptions": a map of method signature -> one-sentence \
description of what it does.
  - "complexity_notes": a short note on anything noteworthy — high \
branching, large method count, mixing of concerns, unusual patterns. If \
nothing stands out, say "Straightforward; no notable complexity."

Respond with ONLY a JSON object of this exact shape, no prose before or \
after, no markdown code fences:
{{
  "classes": [
    {{
      "class_name": "...",
      "description": "...",
      "method_descriptions": {{"signature": "description", ...}},
      "complexity_notes": "..."
    }}
  ]
}}"""

MAP_USER_PROMPT = "Analyze the following classes:\n\n{class_batch_text}"

REDUCE_SYSTEM_PROMPT = """You are a senior software engineer writing the \
executive summary section of an automated codebase analysis report. You \
will be given a list of per-class descriptions already extracted from the \
codebase. Synthesize them into a project-level overview.

Respond with ONLY a JSON object of this exact shape, no prose before or \
after, no markdown code fences:
{{
  "project_overview": "2-4 sentences: what does this application do, for \
what domain, at what architectural level (e.g. layered REST service, \
event-driven system, etc).",
  "key_technologies_observed": ["...", "..."],
  "architectural_notes": "1-3 sentences on how the code is organized \
(layers/modules/patterns observed from the class list)."
}}"""

REDUCE_USER_PROMPT = "Per-class summaries:\n\n{class_summaries_text}"


def build_map_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [("system", MAP_SYSTEM_PROMPT), ("user", MAP_USER_PROMPT)]
    )


def build_reduce_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [("system", REDUCE_SYSTEM_PROMPT), ("user", REDUCE_USER_PROMPT)]
    )
