"""
src/extractor.py

End-to-end pipeline:
    repo_loader -> java_parser -> chunker -> llm_analyzer -> schema -> JSON file

This is the module main.py calls; it has no CLI/env concerns of its own,
which keeps it easy to unit test (see tests/test_extractor.py).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from config import Settings
from src.chunker import build_cards, pack_into_batches
from src.java_parser import ClassFact, JavaParseError, parse_java_file
from src.llm_analyzer import LLMAnalyzer
from src.repo_loader import ensure_repo_cloned, iter_source_files
from src.schema import (
    AnalysisMeta,
    ClassOutput,
    CodebaseKnowledge,
    MethodOutput,
    ProjectOverview,
)

logger = logging.getLogger(__name__)


def parse_all_classes(settings: Settings) -> tuple[list[ClassFact], int]:
    """Load the repo and statically parse every source file into ClassFacts.
    Returns (class_facts, files_analyzed). Parse errors are logged and
    skipped rather than aborting the whole run — one malformed file
    shouldn't block analysis of the other 199.
    """
    repo_root = ensure_repo_cloned(settings.repo_url, settings.repo_local_path)
    class_facts: list[ClassFact] = []
    files_analyzed = 0

    for source_file in iter_source_files(
        repo_root, settings.source_extensions, settings.excluded_dir_names
    ):
        files_analyzed += 1
        try:
            class_facts.extend(parse_java_file(source_file.relative_path, source_file.content))
        except JavaParseError as exc:
            logger.warning("Skipping unparseable file: %s", exc)

    return class_facts, files_analyzed


def run_llm_analysis(
    analyzer: LLMAnalyzer, class_facts: list[ClassFact]
) -> tuple[list[ClassOutput], ProjectOverview, int]:
    """Runs the map-reduce LLM passes and merges results back onto the
    statically-extracted facts (so signatures/line counts always come
    from the AST, never from the LLM)."""
    cards = build_cards(class_facts)
    batches = pack_into_batches(cards, token_budget=8000)  # see config for default

    facts_by_name = {cf.name: cf for cf in class_facts}
    llm_summaries_by_class: dict[str, dict] = {}

    for i, batch in enumerate(batches, start=1):
        logger.info("Analyzing batch %d/%d (%d classes)...", i, len(batches), len(batch.cards))
        result = analyzer.analyze_batch(batch)
        for class_result in result.get("classes", []):
            llm_summaries_by_class[class_result["class_name"]] = class_result

    class_outputs: list[ClassOutput] = []
    for cf in class_facts:
        llm_data = llm_summaries_by_class.get(
            cf.name,
            {"description": "No LLM summary generated.", "method_descriptions": {}, "complexity_notes": ""},
        )
        method_descs = llm_data.get("method_descriptions", {})
        methods_out = [
            MethodOutput(
                signature=m.signature,
                description=method_descs.get(m.signature, ""),
                complexity_score=m.complexity_score,
                line_count=m.line_count,
            )
            for m in cf.methods
        ]
        class_outputs.append(
            ClassOutput(
                name=cf.name,
                kind=cf.kind,
                package=cf.package,
                file_path=cf.file_path,
                extends=cf.extends,
                implements=cf.implements,
                annotations=cf.annotations,
                fields=cf.fields,
                description=llm_data.get("description", ""),
                complexity_notes=llm_data.get("complexity_notes", ""),
                methods=methods_out,
            )
        )

    overview_input = [
        {"class_name": c["class_name"], "description": c["description"]}
        for c in llm_summaries_by_class.values()
    ]
    overview_raw = analyzer.synthesize_overview(overview_input)
    overview = ProjectOverview(**overview_raw)

    return class_outputs, overview, len(batches)


def run_full_pipeline(settings: Settings) -> CodebaseKnowledge:
    class_facts, files_analyzed = parse_all_classes(settings)
    analyzer = LLMAnalyzer(settings)
    class_outputs, overview, batches_used = run_llm_analysis(analyzer, class_facts)

    return CodebaseKnowledge(
        meta=AnalysisMeta(
            source_repo=settings.repo_url,
            files_analyzed=files_analyzed,
            classes_analyzed=len(class_outputs),
            llm_model=settings.llm_model,
            llm_batches_used=batches_used,
        ),
        overview=overview,
        classes=class_outputs,
    )


def write_output(knowledge: CodebaseKnowledge, output_path: str) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(knowledge.model_dump(), indent=2), encoding="utf-8")
    logger.info("Wrote structured knowledge to %s", path)
