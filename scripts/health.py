"""`make health`: print component table; exit 1 if a required component fails.

LLM availability is shown separately and only fails the check with STRICT_LLM=1.
Runs inside the app container and queries the app's own endpoints.
"""
import json
import os
import sys
import urllib.error
import urllib.request

BASE = os.environ.get("APP_URL", "http://127.0.0.1:8000")


def _get(path: str) -> dict:
    try:
        with urllib.request.urlopen(BASE + path, timeout=15) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:  # 503 still carries the JSON body
        return json.load(e)
    except OSError as e:
        return {"status": "fail", "error": f"app unreachable: {e}"}


def _row(name: str, info: dict, required: bool) -> str:
    details = ", ".join(f"{k}={v}" for k, v in info.items() if k != "status")
    tag = "required" if required else "optional"
    return f"  {name:10} {info.get('status', '?'):12} {tag:9} {details}"


def main() -> int:
    version = _get("/version")
    health = _get("/health")
    llm = _get("/health/llm")
    strict = os.environ.get("STRICT_LLM") == "1"

    print(f"app       git={version.get('git_sha')} config={version.get('config_version')} "
          f"sha256={str(version.get('config_sha256'))[:12]}")
    print(f"overall   {health.get('status')}")
    for name, info in health.get("components", {}).items():
        print(_row(name, info, name in ("postgres", "vector", "domain")))
    print(_row("llm", {k: v for k, v in llm.items()}, strict))

    code = 0
    if health.get("status") == "fail":
        print("FAIL: a required component is down")
        code = 1
    if llm.get("status") != "ok":
        if strict:
            print("FAIL: LLM unavailable and STRICT_LLM=1")
            code = 1
        else:
            print("WARN: LLM unavailable (does not fail the check; use STRICT_LLM=1 to require it)")
    if code == 0:
        print("OK")
    return code


if __name__ == "__main__":
    sys.exit(main())
