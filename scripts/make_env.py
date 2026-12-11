"""Create .env from .env.example with random secrets. Standard library only.

Never overwrites an existing .env: regenerating tokens would desynchronise
clients from the running services.
"""
import secrets
import sys
from pathlib import Path


def _is_secret(key: str) -> bool:
    return key.endswith("_PASSWORD") or key.startswith("NIMBUS_TOKEN_")


def main(root: Path) -> int:
    target = root / ".env"
    if target.exists():
        print(f".env already exists at {target}; left unchanged.")
        return 0
    lines = []
    for line in (root / ".env.example").read_text().splitlines():
        key, sep, value = line.partition("=")
        if sep and not line.startswith("#") and value == "" and _is_secret(key):
            line = f"{key}={secrets.token_urlsafe(32)}"
        lines.append(line)
    target.write_text("\n".join(lines) + "\n")
    target.chmod(0o600)
    print(f"Created {target}. Fill OPENROUTER_API_KEY by hand.")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(__file__).resolve().parents[1]))
