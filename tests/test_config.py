from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from common.config import load_config
from common.settings import Settings

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"


def test_baseline_loads():
    cfg, digest = load_config("baseline", CONFIG_DIR)
    assert cfg.config_version == "baseline-0.3.0"
    assert cfg.retrieval.embeddings.model == "intfloat/multilingual-e5-small"
    assert cfg.llm.model == "anthropic/claude-haiku-5.5"
    assert len(digest) == 64


def test_unknown_field_rejected(tmp_path):
    data = yaml.safe_load((CONFIG_DIR / "baseline.yaml").read_text())
    data["llm"]["temprature"] = 0.5
    (tmp_path / "typo.yaml").write_text(yaml.safe_dump(data))
    with pytest.raises(ValidationError, match="temprature"):
        load_config("typo", tmp_path)


def test_settings_repr_hides_key(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-secret")
    s = Settings()
    assert "sk-or-secret" not in repr(s)
    assert "sk-or-secret" not in str(s)
    assert s.openrouter_api_key.get_secret_value() == "sk-or-secret"


def test_tokens_from_env(monkeypatch):
    monkeypatch.setenv("NIMBUS_TOKEN_ALICE", "t1")
    monkeypatch.setenv("NIMBUS_TOKEN_BORIS", "t2")
    monkeypatch.setenv("NIMBUS_TOKEN_EMPTY", "")
    tokens = Settings().tokens
    assert tokens["t1"] == "alice"
    assert tokens["t2"] == "boris"
    assert "" not in tokens
