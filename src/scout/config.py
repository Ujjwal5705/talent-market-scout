"""Reads keys from .env or the environment and builds the API clients."""

import os

from dotenv import dotenv_values

from scout.adzuna import AdzunaClient
from scout.context import ScoutContext
from scout.llm import ScoutLLM

KEYS = ("GROQ_API_KEY", "ADZUNA_APP_ID", "ADZUNA_APP_KEY")


def read_env_file(path: str | None = None) -> None:
    """A key filled in .env wins over one the shell already has. Blank lines are ignored."""
    for name, value in dotenv_values(path).items():
        if value:
            os.environ[name] = value


read_env_file()


class MissingKeys(Exception):
    """One or more API keys are not set."""


def load_context(**options) -> ScoutContext:
    values = {name: (os.getenv(name) or "").strip() for name in KEYS}
    missing = [name for name, value in values.items() if not value]
    if missing:
        raise MissingKeys(
            f"Missing {', '.join(missing)}. Copy .env.example to .env and fill in your keys."
        )
    return ScoutContext(
        llm=ScoutLLM(values["GROQ_API_KEY"]),
        jobs=AdzunaClient(values["ADZUNA_APP_ID"], values["ADZUNA_APP_KEY"]),
        **options,
    )
