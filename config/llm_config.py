"""Shared Groq LLM configuration for all agents."""

import os

from crewai import LLM
from dotenv import load_dotenv

# Load variables from the .env file in the project root
load_dotenv()

DEFAULT_MODEL = "openai/gpt-oss-120b"


class ConfigError(Exception):
    """Raised when required configuration is missing or invalid."""


def get_llm(temperature: float = 0.3, max_tokens: int = 2048) -> LLM:
    """Build and return the shared Groq LLM used by every agent."""
    api_key = (os.getenv("GROQ_API_KEY") or "").strip()

    if not api_key or api_key.startswith("your_") or "paste_your" in api_key:
        raise ConfigError(
            "GROQ_API_KEY is missing or still a placeholder. "
            "Add your real key to the .env file in the project root."
        )

    model = (os.getenv("GROQ_MODEL") or DEFAULT_MODEL).strip()

    # CrewAI (via LiteLLM) expects the provider prefix "groq/"
    if not model.startswith("groq/"):
        model = f"groq/{model}"

    return LLM(
        model=model,
        api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens,
    )