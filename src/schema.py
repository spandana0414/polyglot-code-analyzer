"""
src/schema.py

Requirement addressed (PDF, "Knowledge Extraction" + "Structured Output"):
    "Ensure the extracted knowledge is structured in a well-organized,
     readable, and easily consumable JSON format."

Pydantic models double as the single source of truth for the final JSON
shape and give us validation for free — if the assembled output doesn't
match this schema, extractor.py fails fast instead of writing malformed
output to disk.
"""
from __future__ import annotations

from pydantic import BaseModel


class MethodOutput(BaseModel):
    signature: str
    description: str
    complexity_score: int
    line_count: int


class ClassOutput(BaseModel):
    name: str
    kind: str
    package: str
    file_path: str
    extends: str | None = None
    implements: list[str] = []
    annotations: list[str] = []
    fields: list[str] = []
    description: str
    complexity_notes: str
    methods: list[MethodOutput] = []


class ProjectOverview(BaseModel):
    project_overview: str
    key_technologies_observed: list[str] = []
    architectural_notes: str


class AnalysisMeta(BaseModel):
    source_repo: str
    files_analyzed: int
    classes_analyzed: int
    llm_model: str
    llm_batches_used: int


class CodebaseKnowledge(BaseModel):
    meta: AnalysisMeta
    overview: ProjectOverview
    classes: list[ClassOutput]
