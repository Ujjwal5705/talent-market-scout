import os

import pytest

from scout.config import MissingKeys, load_context, read_env_file


def test_env_file_wins_over_a_key_already_in_the_shell(monkeypatch, tmp_path):
    monkeypatch.setenv("GROQ_API_KEY", "from-shell")
    env_file = tmp_path / ".env"
    env_file.write_text("GROQ_API_KEY=from-file\n")
    read_env_file(str(env_file))
    assert os.environ["GROQ_API_KEY"] == "from-file"


def test_blank_line_in_env_file_keeps_the_shell_key(monkeypatch, tmp_path):
    monkeypatch.setenv("GROQ_API_KEY", "from-shell")
    env_file = tmp_path / ".env"
    env_file.write_text("GROQ_API_KEY=\n")
    read_env_file(str(env_file))
    assert os.environ["GROQ_API_KEY"] == "from-shell"


def test_missing_keys_are_named(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "x")
    monkeypatch.setenv("ADZUNA_APP_ID", "x")
    monkeypatch.delenv("ADZUNA_APP_KEY", raising=False)
    with pytest.raises(MissingKeys, match="ADZUNA_APP_KEY"):
        load_context()
