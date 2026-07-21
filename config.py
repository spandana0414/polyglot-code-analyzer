"""
config.py

Centralized configuration for the analyzer.
"""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


# Always load .env from the same directory as config.py
BASE_DIR = Path(__file__).resolve().parent
ENV_FILE = BASE_DIR / ".env"

load_dotenv(dotenv_path=ENV_FILE, override=True)


@dataclass(frozen=True)
class Settings:
    # LLM provider
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "").strip()
    llm_model: str = os.getenv("LLM_MODEL", "gpt-4o-mini").strip()
    llm_temperature: float = float(
        os.getenv("LLM_TEMPERATURE", "0.1")
    )

    # Token budgeting
    token_budget_per_call: int = int(
        os.getenv("TOKEN_BUDGET_PER_CALL", "6000")
    )

    # Repository
    repo_url: str = os.getenv(
        "REPO_URL",
        "https://github.com/codejsha/spring-rest-sakila",
    )

    repo_local_path: str = os.getenv(
        "REPO_LOCAL_PATH",
        "./workdir/spring-rest-sakila",
    )

    # Output
    output_path: str = os.getenv(
        "OUTPUT_PATH",
        "./output/knowledge.json",
    )

    # File selection
    source_extensions: tuple[str, ...] = (".java",)

    excluded_dir_names: tuple[str, ...] = (
        ".git",
        "build",
        "out",
        "target",
        "gradle",
        ".gradle",
        "node_modules",
    )


settings = Settings()


def validate_settings(config: Settings) -> None:
    """Validate required settings before starting the pipeline."""

    if not config.openai_api_key:
        raise ValueError(
            "OPENAI_API_KEY is missing. Add it to the .env file."
        )

    placeholder_values = {
        "sk-your-api-key-here",
        "sk-your-key-here",
        "your-real-api-key",
        "your-api-key",
    }

    if config.openai_api_key.lower() in placeholder_values:
        raise ValueError(
            "OPENAI_API_KEY still contains a placeholder value. "
            "Replace it with a valid OpenAI API key."
        )


validate_settings(settings)

# Safe diagnostic; never print the complete API key
print(f".env location: {ENV_FILE}")
print(f".env exists: {ENV_FILE.exists()}")
print(
    "OpenAI key loaded:",
    bool(settings.openai_api_key),
)
print(
    "OpenAI key prefix:",
    settings.openai_api_key[:7] + "..."
    if settings.openai_api_key
    else "missing",
)