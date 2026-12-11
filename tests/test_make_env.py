import shutil
from pathlib import Path

from scripts import make_env

ROOT = Path(__file__).resolve().parents[1]


def _parse(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text().splitlines():
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            out[k] = v
    return out


def _prepare(tmp_path: Path) -> Path:
    shutil.copy(ROOT / ".env.example", tmp_path / ".env.example")
    return tmp_path


def test_make_env_creates_with_random_secrets(tmp_path):
    root = _prepare(tmp_path)
    assert make_env.main(root) == 0
    env = _parse(root / ".env")
    secret_keys = [k for k in env if k.endswith("_PASSWORD") or k.startswith("NIMBUS_TOKEN_")]
    assert len(secret_keys) == 9
    values = [env[k] for k in secret_keys]
    assert all(len(v) >= 32 for v in values)
    assert len(set(values)) == len(values)
    assert env["OPENROUTER_API_KEY"] == ""
    assert env["CONFIG"] == "baseline"


def test_make_env_does_not_overwrite(tmp_path):
    root = _prepare(tmp_path)
    make_env.main(root)
    before = (root / ".env").read_bytes()
    assert make_env.main(root) == 0
    assert (root / ".env").read_bytes() == before
