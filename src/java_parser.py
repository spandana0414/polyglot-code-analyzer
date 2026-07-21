"""
src/java_parser.py

This is the "deterministic" half of the hybrid strategy explained in the
README: anything that can be extracted exactly (class names, method
signatures, field lists, a complexity proxy) is pulled straight from the
AST with `javalang`, rather than asked of the LLM. This means:
  - Method signatures in the final JSON are never hallucinated.
  - We only spend LLM tokens on things that genuinely require language
    understanding: natural-language descriptions and complexity commentary.

Requirement addressed (PDF, "Knowledge Extraction"):
    "Key methods, method signatures, and descriptions."
    "Code complexity and other noteworthy aspects."
"""
from __future__ import annotations

from dataclasses import dataclass, field

import javalang

# Keywords/node types that roughly correspond to branching / cyclomatic
# complexity. Not a formal McCabe implementation, but a fast, dependency-free
# proxy that is good enough to flag "this method is doing a lot" for the LLM
# to comment on, and to sort/filter noteworthy methods.
_BRANCH_NODE_TYPES = (
    javalang.tree.IfStatement,
    javalang.tree.ForStatement,
    javalang.tree.WhileStatement,
    javalang.tree.DoStatement,
    javalang.tree.SwitchStatementCase,
    javalang.tree.CatchClause,
    javalang.tree.TernaryExpression,
)


@dataclass
class MethodFact:
    name: str
    signature: str
    modifiers: list[str]
    return_type: str
    parameters: list[str]
    line_count: int
    complexity_score: int
    body_excerpt: str  # trimmed source used as LLM input, not full method


@dataclass
class ClassFact:
    name: str
    kind: str  # "class", "interface", "enum", "annotation"
    package: str
    file_path: str
    extends: str | None
    implements: list[str]
    annotations: list[str]
    fields: list[str]
    methods: list[MethodFact] = field(default_factory=list)


class JavaParseError(RuntimeError):
    pass


def parse_java_file(relative_path: str, source: str) -> list[ClassFact]:
    """Parse one .java file into zero or more ClassFacts (a file can
    declare multiple top-level types).
    """
    try:
        tree = javalang.parse.parse(source)
    except (javalang.parser.JavaSyntaxError, javalang.tokenizer.LexerError) as exc:
        raise JavaParseError(f"{relative_path}: {exc}") from exc

    package = tree.package.name if tree.package else ""
    source_lines = source.splitlines()
    facts: list[ClassFact] = []

    # NOTE: javalang's tree.filter() only matches an exact single type per
    # call (passing a tuple silently matches nothing), so we query each
    # declaration type separately and merge, preserving source order by
    # each node's line position.
    _KIND_BY_TYPE = {
        javalang.tree.ClassDeclaration: "class",
        javalang.tree.InterfaceDeclaration: "interface",
        javalang.tree.EnumDeclaration: "enum",
        javalang.tree.AnnotationDeclaration: "annotation",
    }
    all_nodes = []
    for node_type in _KIND_BY_TYPE:
        all_nodes.extend(tree.filter(node_type))
    all_nodes.sort(key=lambda pair: (pair[1].position.line if pair[1].position else 0))

    for _, node in all_nodes:
        kind = _KIND_BY_TYPE[type(node)]

        extends = None
        if getattr(node, "extends", None):
            ext = node.extends
            extends = ext.name if not isinstance(ext, list) else ", ".join(e.name for e in ext)

        implements = []
        if getattr(node, "implements", None):
            implements = [i.name for i in node.implements]

        annotations = [f"@{a.name}" for a in (node.annotations or [])]

        fields_list = []
        for f in getattr(node, "fields", []) or []:
            type_name = _type_to_str(f.type)
            for declarator in f.declarators:
                fields_list.append(f"{type_name} {declarator.name}")

        methods = []
        for m in getattr(node, "methods", []) or []:
            methods.append(_extract_method(m, source_lines))

        facts.append(
            ClassFact(
                name=node.name,
                kind=kind,
                package=package,
                file_path=relative_path,
                extends=extends,
                implements=implements,
                annotations=annotations,
                fields=fields_list,
                methods=methods,
            )
        )
    return facts


def _extract_method(m, source_lines: list[str]) -> MethodFact:
    params = [f"{_type_to_str(p.type)} {p.name}" for p in m.parameters]
    return_type = _type_to_str(m.return_type) if m.return_type else "void"
    modifiers = sorted(m.modifiers)
    signature = f"{' '.join(modifiers) + ' ' if modifiers else ''}{return_type} {m.name}({', '.join(params)})"

    complexity = 1  # base complexity
    if m.body:
        for _, node in _safe_walk(m.body):
            if isinstance(node, _BRANCH_NODE_TYPES):
                complexity += 1

    start = m.position.line if m.position else None
    end = _estimate_end_line(m, start, len(source_lines))
    line_count = (end - start + 1) if start and end else 0
    excerpt = (
        "\n".join(source_lines[start - 1:end]) if start and end else ""
    )
    # Cap excerpt length defensively — even a single pathological method
    # shouldn't blow the per-call token budget by itself.
    if len(excerpt) > 2000:
        excerpt = excerpt[:2000] + "\n// ... [truncated for LLM input] ..."

    return MethodFact(
        name=m.name,
        signature=signature,
        modifiers=modifiers,
        return_type=return_type,
        parameters=params,
        line_count=line_count,
        complexity_score=complexity,
        body_excerpt=excerpt,
    )


def _safe_walk(node):
    """Manually recurse through javalang nodes/lists and yield every
    descendant Node. We don't use Node.filter() here because a method
    `.body` is a *list* of statements (not a single Node with .filter),
    and this needs to work uniformly over both."""
    if isinstance(node, javalang.tree.Node):
        yield None, node
        children = node.children
    elif isinstance(node, (list, tuple)):
        children = node
    else:
        return

    for child in children:
        yield from _safe_walk(child)


def _estimate_end_line(method_node, start, file_len) -> int | None:
    """javalang doesn't give end-line directly; approximate it by finding
    the max line number of any descendant node. Good enough for excerpting."""
    if start is None:
        return None
    max_line = start
    if method_node.body:
        for _, node in _safe_walk(method_node.body):
            pos = getattr(node, "position", None)
            if pos and pos.line and pos.line > max_line:
                max_line = pos.line
    return min(max_line + 1, file_len)  # +1 slack for closing brace


def _type_to_str(t) -> str:
    if t is None:
        return "void"
    name = getattr(t, "name", str(t))
    dims = "[]" * len(getattr(t, "dimensions", []) or [])
    return f"{name}{dims}"
