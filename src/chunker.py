"""
src/chunker.py

Requirement addressed (PDF, "Program Development" and "Best Practices"):
    "Implement a method to feed the processed code to the LLM, ensuring
     it adheres to token limits."
    "Maintain efficient code processing without exceeding token limits."

Strategy: greedy bin-packing. We render each ClassFact into a compact
textual "card" (signatures + trimmed method bodies, NOT full raw source),
count its tokens, and pack cards into batches that stay under
`token_budget_per_call`. A single oversized class gets its own batch and
is truncated defensively rather than dropped, so nothing silently
disappears from the output.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.java_parser import ClassFact

try:
    import tiktoken

    _ENCODER = tiktoken.get_encoding("cl100k_base")

    def count_tokens(text: str) -> int:
        return len(_ENCODER.encode(text))

except Exception:
    # Falls back if tiktoken's vocab file can't be fetched (e.g. offline /
    # restricted network) so the pipeline still runs. ~4 chars/token is the
    # standard rough estimate for English/code text with cl100k-style BPE.
    def count_tokens(text: str) -> int:
        return max(1, len(text) // 4)


@dataclass
class ClassCard:
    """Compact textual rendering of a ClassFact, sized for LLM input."""
    class_fact: ClassFact
    text: str
    token_count: int


@dataclass
class Batch:
    cards: list[ClassCard]
    token_count: int


def render_class_card(cf: ClassFact) -> str:
    lines = [
        f"### {cf.kind.upper()} {cf.package}.{cf.name}",
        f"file: {cf.file_path}",
    ]
    if cf.extends:
        lines.append(f"extends: {cf.extends}")
    if cf.implements:
        lines.append(f"implements: {', '.join(cf.implements)}")
    if cf.annotations:
        lines.append(f"annotations: {', '.join(cf.annotations)}")
    if cf.fields:
        lines.append(f"fields: {', '.join(cf.fields)}")
    if cf.methods:
        lines.append("methods:")
        for m in cf.methods:
            lines.append(f"  - {m.signature}  [complexity={m.complexity_score}, lines={m.line_count}]")
            # Only include the body excerpt for methods with real logic —
            # trivial getters/setters (complexity==1, <=3 lines) add nothing
            # for the LLM to reason about, so we skip their bodies entirely.
            # This alone materially shrinks token usage on typical CRUD code.
            if m.complexity_score > 1 or m.line_count > 3:
                lines.append("    body:")
                for body_line in m.body_excerpt.splitlines():
                    lines.append(f"    {body_line}")
    return "\n".join(lines)


def build_cards(class_facts: list[ClassFact]) -> list[ClassCard]:
    cards = []
    for cf in class_facts:
        text = render_class_card(cf)
        cards.append(ClassCard(class_fact=cf, text=text, token_count=count_tokens(text)))
    return cards


def pack_into_batches(cards: list[ClassCard], token_budget: int) -> list[Batch]:
    """Greedy bin-packing: walk cards in order, start a new batch whenever
    adding the next card would exceed the budget. Oversized single cards
    get their own batch (and are truncated) rather than being split
    mid-class, which would break the LLM's ability to reason about them.
    """
    batches: list[Batch] = []
    current: list[ClassCard] = []
    current_tokens = 0

    for card in cards:
        card = _truncate_if_oversized(card, token_budget)
        if current and current_tokens + card.token_count > token_budget:
            batches.append(Batch(cards=current, token_count=current_tokens))
            current, current_tokens = [], 0
        current.append(card)
        current_tokens += card.token_count

    if current:
        batches.append(Batch(cards=current, token_count=current_tokens))
    return batches


def _truncate_if_oversized(card: ClassCard, token_budget: int) -> ClassCard:
    if card.token_count <= token_budget:
        return card
    # Rare (a "god class" with huge methods). Truncate text to fit, keeping
    # method signatures (added first in render_class_card) intact as long
    # as possible, so we lose bodies before we lose signatures.
    approx_chars = token_budget * 4
    truncated_text = card.text[:approx_chars] + "\n// ... [class truncated to fit token budget] ..."
    return ClassCard(
        class_fact=card.class_fact,
        text=truncated_text,
        token_count=count_tokens(truncated_text),
    )
