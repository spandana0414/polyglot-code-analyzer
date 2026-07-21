"""
src/repo_loader.py

Requirement addressed (PDF, "Program Development"):
    "Develop a mechanism to read and process the selected codebase efficiently."

Responsibilities:
    1. Get the target codebase onto local disk (clone if missing, reuse if
       already present so re-runs during development are fast).
    2. Walk the tree and return only the source files we care about,
       skipping build artifacts, VCS metadata, and other noise so we never
       waste LLM tokens analyzing generated/irrelevant files.
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator


@dataclass(frozen=True)
class SourceFile:
    absolute_path: Path
    relative_path: str  # path relative to repo root, used as a stable ID
    content: str


class RepoLoadError(RuntimeError):
    pass


def ensure_repo_cloned(repo_url: str, local_path: str) -> Path:
    """Clone `repo_url` into `local_path` if it isn't already there.

    Idempotent: safe to call on every run. Uses a shallow clone (depth=1)
    since we only need the current snapshot, not full history — keeps
    "reading the codebase" fast for large repos.
    """
    dest = Path(local_path)
    if dest.exists() and any(dest.iterdir()):
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        ["git", "clone", "--depth", "1", repo_url, str(dest)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RepoLoadError(f"git clone failed: {result.stderr.strip()}")
    return dest


def iter_source_files(
    repo_root: Path,
    extensions: tuple[str, ...],
    excluded_dir_names: tuple[str, ...],
) -> Iterator[SourceFile]:
    """Yield every source file under `repo_root` matching `extensions`,
    pruning excluded directories (build output, .git, etc.) as we walk
    so we never even open files we're going to discard.
    """
    for path in _walk(repo_root, excluded_dir_names):
        if path.suffix in extensions:
            try:
                content = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if not content.strip():
                continue  # skip empty files, nothing to extract
            yield SourceFile(
                absolute_path=path,
                relative_path=str(path.relative_to(repo_root)),
                content=content,
            )


def _walk(root: Path, excluded_dir_names: tuple[str, ...]) -> Iterator[Path]:
    for entry in sorted(root.iterdir()):
        if entry.is_dir():
            if entry.name in excluded_dir_names:
                continue
            yield from _walk(entry, excluded_dir_names)
        else:
            yield entry
