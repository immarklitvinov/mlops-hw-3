"""Host-side release helpers for `make switch` (stdlib only).

    python3 scripts/release.py set-config candidate   # rewrite ONLY the CONFIG= line of .env
    python3 scripts/release.py verify candidate       # /version serves it -> append reports/release/history.log
    python3 scripts/release.py show                   # what is running now

.env keeps the deployed config, so a later `make up` starts the same version instead of silently
falling back to baseline. Secrets in .env are never read into output.
"""
import json
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agent_client as api  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HISTORY = ROOT / "reports" / "release" / "history.log"


def version(timeout: float = 3) -> dict | None:
    try:
        with urllib.request.urlopen(api.APP_URL + "/version", timeout=timeout) as r:
            return json.loads(r.read())
    except OSError:
        return None


def set_config(name: str) -> None:
    env = ROOT / ".env"
    lines = env.read_text().splitlines()
    hit = [i for i, line in enumerate(lines) if line.startswith("CONFIG=")]
    if hit:
        lines[hit[-1]] = f"CONFIG={name}"
    else:
        lines.append(f"CONFIG={name}")
    env.write_text("\n".join(lines) + "\n")
    print(f".env: CONFIG={name}")


def verify(name: str) -> int:
    before = None
    if HISTORY.exists() and HISTORY.read_text().strip():
        before = HISTORY.read_text().strip().splitlines()[-1].split()[3]
    for _ in range(30):  # compose --wait already waited for healthy; /version is immediate
        v = version()
        if v:
            break
        time.sleep(1)
    if not v or v["config"] != name:
        print(f"switch FAILED: app serves {v and v['config']!r}, expected {name!r}")
        return 1
    HISTORY.parent.mkdir(parents=True, exist_ok=True)
    line = (f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} switch {before or '-'} "
            f"{v['release_id']} config={name} config_version={v['config_version']} prompt={v['prompt_version']} "
            f"git={v['git_sha']}")
    with HISTORY.open("a") as f:
        f.write(line + "\n")
    print(f"now serving {v['release_id']} ({name}, {v['config_version']}, prompt {v['prompt_version']})\n"
          f"history: {HISTORY.relative_to(ROOT)}")
    return 0


def show() -> int:
    v = version()
    print(json.dumps(v, ensure_ascii=False, indent=1) if v else "app is not reachable on " + api.APP_URL)
    return 0 if v else 1


if __name__ == "__main__":
    cmd, arg = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else None)
    sys.exit({"set-config": lambda: set_config(arg) or 0, "verify": lambda: verify(arg), "show": show}[cmd]())
