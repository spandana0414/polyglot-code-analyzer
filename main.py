"""
main.py

CLI entrypoint. Run:
    python main.py
    python main.py --repo-url https://github.com/other/project --output out.json
"""
from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import replace

from config import settings as default_settings
from src.extractor import run_full_pipeline, write_output

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze a Java codebase and extract structured knowledge via an LLM."
    )
    parser.add_argument("--repo-url", default=None, help="Git URL of the codebase to analyze")
    parser.add_argument("--output", default=None, help="Path to write the output JSON")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings = default_settings
    overrides = {}
    if args.repo_url:
        overrides["repo_url"] = args.repo_url
    if args.output:
        overrides["output_path"] = args.output
    if overrides:
        settings = replace(settings, **overrides)

    try:
        knowledge = run_full_pipeline(settings)
    except Exception:
        logger.exception("Pipeline failed")
        return 1

    write_output(knowledge, settings.output_path)
    logger.info(
        "Done. Analyzed %d files / %d classes in %d LLM batches.",
        knowledge.meta.files_analyzed,
        knowledge.meta.classes_analyzed,
        knowledge.meta.llm_batches_used,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
